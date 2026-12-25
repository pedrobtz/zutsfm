# Portions derived from Chronos-2, Copyright Amazon.com, Inc. or its affiliates.
# Translated and modified for R/zulm by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Chronos-2 on zulm's tensor runtime (zulm design §7.9, D33).
#
# An encoder-only T5 whose every block pairs attention over time with
# attention across the series of a task. zulm holds the network, one graph
# per input shape, built once and cached. R keeps what the reference
# computes outside it, on doubles (zulm D39): the instance normalisation
# and arcsinh, patching, the time encoding, the time and group masks, the
# inverse transform and the quantile-channel selection.
#
# Layouts are zulm's, feature-first and column-major: PyTorch's (B, L, D) is
# c(D, L, B), and a PyTorch weight [out, in] is the array c(in, out).

# The reference masks with the most negative float32, not -Inf, so a query
# whose keys are all masked (in the group pass, a padded step that no row
# of its task observes) averages over them instead of dividing zero by
# zero; the port keeps that. It also keeps the masks' arithmetic finite:
# (1 - attended) * -Inf is NaN wherever a key is attended.
CHRONOS2_MASKED <- -3.4028234663852886e38

chronos2_zulm_store <- function(weights, config) {
  map <- chronos2_weight_map(config)
  if (!is.list(weights) || is.null(names(weights))) {
    zuk_abort_checkpoint(
      "Chronos-2 requires a complete named state dict.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      expected = names(map), actual = names(weights)
    )
  }
  missing <- setdiff(names(map), names(weights))
  unexpected <- setdiff(names(weights), names(map))
  if (length(missing) || length(unexpected)) {
    zuk_abort_checkpoint(
      "Chronos-2 checkpoint tensors do not map exactly onto the native module.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = if (length(missing)) missing[[1]] else unexpected[[1]],
      expected = names(map), actual = names(weights)
    )
  }
  spec <- chronos2_expected_state_spec(config)
  for (source in names(map)) {
    value <- weights[[source]]
    # zulm reads a row-major [out, in] tensor as the array c(in, out)
    actual <- as.integer(if (is.null(dim(value))) length(value) else dim(value))
    expected <- rev(as.integer(spec[[source]]))
    if (!is.numeric(value) || !identical(actual, expected)) {
      zuk_abort_checkpoint(
        "Tensor {.val {source}} is incompatible with the pinned Chronos-2 layout.",
        model_id = config$model_id %||% NA_character_,
        revision = config$revision %||% NA_character_,
        tensor = source,
        expected = list(shape = rev(expected)),
        actual = list(shape = rev(actual))
      )
    }
  }
  p <- zulm::zl_params()
  for (source in names(map)) {
    value <- weights[[source]]
    if (length(dim(value)) <= 1L) value <- as.numeric(value)
    d <- if (is.null(dim(value))) length(value) else dim(value)
    zulm::zl_param(p, map[[source]], d, init = zulm::zl_init_zeros())
    zulm::zl_param_set(p, map[[source]], value)
  }
  p
}

# The network of the reference as a zulm graph. `x` holds the inputs:
# context and future patches c(3 * patch, n, B), reg (i32, B) selecting the
# register token, pos (i32, L), the time mask c(L, L, 1, B), the group mask
# c(B, B, 1, L) and anchor (i32, n_out * B), the forecast tokens.
chronos2_zulm_build <- function(store, config) {
  p <- store
  heads <- as.integer(config$num_heads)
  width <- as.integer(config$d_kv)
  inner <- heads * width
  eps <- as.numeric(config$layer_norm_epsilon)
  theta <- as.numeric(config$rope_theta %||% 10000)
  t <- function(name) zulm::zl_param_tensor(p, name)
  lin <- function(x, name) zulm::zl_crossprod(t(name), x)
  affine <- function(x, name) lin(x, name) + t(paste0(name, "_bias"))
  # `hidden_layer -> relu -> output_layer`, plus a linear skip from the input
  residual_block <- function(x, pre) {
    h <- zulm::zl_relu(affine(x, paste0(pre, ".hidden")))
    affine(h, paste0(pre, ".out")) + affine(x, paste0(pre, ".skip"))
  }
  # T5: no mean subtraction, then a learnable weight
  norm <- function(x, name) zulm::zl_rms_norm(x, eps) * t(name)
  # T5 attention is unscaled: the reference passes scale = 1, folding the
  # usual 1 / sqrt(d_kv) into initialisation. `x` is c(D, L, B) in both
  # passes, so every projection is one product over all tokens. The group
  # pass then swaps the sequence and batch axes of the heads, so that a
  # task's series are the sequence and each time step a batch; projecting
  # after the swap would instead be one matrix-vector product per step.
  attention <- function(x, pre, mask, pos = NULL, group = FALSE) {
    n <- dim(x)[[2L]]
    b <- dim(x)[[3L]]
    split <- function(v) zulm::zl_reshape(v, c(width, heads, n, b))
    q <- split(lin(x, paste0(pre, ".q")))
    k <- split(lin(x, paste0(pre, ".k")))
    v <- split(lin(x, paste0(pre, ".v")))
    if (!is.null(pos)) {
      q <- zulm::zl_rope(q, pos, width, base = theta, mode = "half")
      k <- zulm::zl_rope(k, pos, width, base = theta, mode = "half")
    }
    # c(width, sequence, heads, batch): time then series, or series then time
    perm <- if (group) c(1, 4, 2, 3) else c(1, 3, 2, 4)
    q <- zulm::zl_permute(q, perm)
    k <- zulm::zl_permute(k, perm)
    v <- zulm::zl_permute(v, perm)
    s <- zulm::zl_crossprod(k, q)                          # c(n_k, n_q, heads, batch)
    a <- zulm::zl_softmax(s, mask = mask, scale = 1)
    o <- zulm::zl_crossprod(zulm::zl_permute(v, c(2, 1, 3, 4)), a)  # c(width, n_q, heads, batch)
    # back to c(width, heads, L, B), then the heads joined
    o <- zulm::zl_permute(o, if (group) c(1, 3, 4, 2) else c(1, 3, 2, 4))
    lin(zulm::zl_reshape(o, c(inner, n, b)), paste0(pre, ".o"))
  }
  block <- function(x, pre, input) {
    x <- x + attention(norm(x, paste0(pre, ".time_norm")), paste0(pre, ".time_attn"),
                       input$time_mask, input$pos)
    # Across the series of a task, which has no natural order, so this pass
    # takes no rotary positions.
    x <- x + attention(norm(x, paste0(pre, ".group_norm")), paste0(pre, ".group_attn"),
                       input$group_mask, group = TRUE)
    h <- norm(x, paste0(pre, ".ff_norm"))
    x + lin(zulm::zl_relu(lin(h, paste0(pre, ".wi"))), paste0(pre, ".wo"))
  }
  function(input) {
    context <- residual_block(input$context, "input_embedding")
    future <- residual_block(input$future, "input_embedding")
    b <- dim(context)[[3L]]
    reg <- zulm::zl_get_rows(t("shared"), input$reg)       # c(D, B)
    reg <- zulm::zl_reshape(reg, c(dim(reg)[[1L]], 1L, b))
    x <- zulm::zl_concat(zulm::zl_concat(context, reg, 2), future, 2)
    for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
      x <- block(x, sprintf("blocks.%d", idx), input)
    }
    x <- norm(x, "final_norm")
    d <- dim(x)
    forecast <- zulm::zl_get_rows(zulm::zl_reshape(x, c(d[[1L]], d[[2L]] * d[[3L]])),
                                  input$anchor)
    list(quantiles = residual_block(forecast, "output_embedding"))
  }
}

# `InstanceNorm` on R doubles: whole-series standardisation, so a patch is
# normalised by statistics that include everything after it. Rows are series.
chronos2_zulm_instance_norm <- function(values, observed, epsilon = 1e-5) {
  keep <- observed * 1
  counts <- pmax(rowSums(keep), 1)
  location <- rowSums(values * keep) / counts
  spread <- sqrt(rowSums((values - location)^2 * keep) / counts)
  spread[spread == 0] <- epsilon
  list(loc = zulm_f32(location), scale = zulm_f32(spread))
}

# A patch carries three channels: a sequential time index divided by the
# encoding scale, the values, and the observation mask, as c(3 * patch, n, B).
chronos2_zulm_patches <- function(scaled, observed, patch, time_index) {
  b <- nrow(scaled)
  n <- ncol(scaled) %/% patch
  out <- array(0, c(3L * patch, n, b))
  encoding <- matrix(time_index, patch)
  for (i in seq_len(b)) {
    out[seq_len(patch), , i] <- encoding
    out[patch + seq_len(patch), , i] <- matrix(scaled[i, ] * observed[i, ], patch)
    out[2L * patch + seq_len(patch), , i] <- matrix(as.numeric(observed[i, ]), patch)
  }
  out
}

chronos2_zulm_predict_batch <- function(runtime, contexts, horizons, quantile_levels,
                                        config, groups = NULL) {
  if (!length(contexts)) return(list())
  horizons <- as.integer(horizons)
  patch <- as.integer(config$output_patch_size)
  trained <- as.numeric(config$quantiles)
  matched <- zuk_match_quantile_levels(quantile_levels, trained)
  if (anyNA(matched)) {
    zuk_abort_quantile_levels(
      c(
        "Chronos-2 cannot emit every requested quantile level.",
        "x" = "Unsupported: {.val {as.numeric(quantile_levels)[is.na(matched)]}}.",
        "i" = "Trained levels: {.val {trained}}."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      requested = as.numeric(quantile_levels), supported = trained
    )
  }
  groups <- groups %||% list(id = as.character(seq_along(contexts)),
                             target = rep(TRUE, length(contexts)),
                             future = vector("list", length(contexts)))

  # The encoder is bidirectional, so every future patch a row carries changes
  # its forecast. One pass per output patch count keeps a series' forecast
  # independent of its neighbours' horizons, as TimesFM groups by decode
  # steps. A task's rows attend to one another, so a task stays whole, at the
  # patch count of its longest row.
  ids <- as.character(groups$id)
  n_out <- as.integer(ceiling(horizons / patch))
  n_out <- as.integer(stats::ave(n_out, ids, FUN = max))
  out <- vector("list", length(contexts))
  for (rows in split(seq_along(contexts), n_out)) {
    part <- list(id = ids[rows], target = groups$target[rows],
                 future = groups$future[rows])
    out[rows[part$target]] <- chronos2_zulm_forward(
      runtime, contexts[rows], horizons[rows], n_out[rows][[1L]], matched, config, part
    )
  }
  out[groups$target]
}

# One forward pass over rows that share `n_out`, the output patch count;
# returns one matrix per target row, in row order.
chronos2_zulm_forward <- function(runtime, contexts, horizons, n_out, matched,
                                  config, groups) {
  zuk_check_user_interrupt()
  in_patch <- as.integer(config$input_patch_size)
  patch <- as.integer(config$output_patch_size)
  trained <- as.numeric(config$quantiles)

  # Left-pad each row to a whole number of patches; padding is unobserved.
  limit <- as.integer(config$context_length)
  contexts <- lapply(contexts, function(ctx) utils::tail(as.numeric(ctx), limit))
  width <- as.integer(ceiling(max(vapply(contexts, length, integer(1))) / in_patch) * in_patch)
  rows <- length(contexts)
  values <- matrix(0, rows, width)
  observed <- matrix(FALSE, rows, width)
  for (i in seq_len(rows)) {
    at <- seq.int(width - length(contexts[[i]]) + 1L, width)
    values[i, at] <- contexts[[i]]
    observed[i, at] <- TRUE
  }
  # the reference reads the context in float32
  values <- zulm_f32(values)
  stats <- chronos2_zulm_instance_norm(values, observed)
  scale <- function(v) asinh(zulm_f32((v - stats$loc) / stats$scale))

  padded <- n_out * patch
  # Known future values ride in the future patches; absent ones stay zero
  # and unobserved, which is how a pure forecast request looks.
  future_values <- matrix(0, rows, padded)
  future_observed <- matrix(FALSE, rows, padded)
  for (i in seq_along(groups$future)) {
    ahead <- groups$future[[i]]
    if (is.null(ahead)) next
    future_values[i, seq_along(ahead)] <- as.numeric(ahead)
    future_observed[i, seq_along(ahead)] <- TRUE
  }
  future_values <- zulm_f32(future_values)

  encoding <- as.numeric(config$time_encoding_scale)
  context_patches <- chronos2_zulm_patches(
    scale(values), observed, in_patch, seq(-width, -1) / encoding
  )
  future_patches <- chronos2_zulm_patches(
    scale(future_values), future_observed, patch, seq(0, padded - 1) / encoding
  )

  # A context patch is attended when any of its steps is observed; the
  # register token and the future patches always are.
  seen <- t(vapply(seq_len(rows), function(i) {
    colSums(matrix(observed[i, ], in_patch)) > 0
  }, logical(width %/% in_patch)))
  if (width %/% in_patch == 1L) seen <- matrix(seen, rows)
  attend <- cbind(seen, matrix(TRUE, rows, 1L + n_out)) * 1
  steps <- ncol(attend)
  time_mask <- array(0, c(steps, steps, 1L, rows))
  for (i in seq_len(rows)) {
    time_mask[, , 1L, i] <- (1 - attend[i, ]) * CHRONOS2_MASKED
  }
  # Rows share a task when they share an id; the group pass attends only
  # within a task, and only where the attended row is observed at that step.
  same <- outer(groups$id, groups$id, `==`) * 1          # [query, key]
  group_mask <- array(0, c(rows, rows, 1L, steps))
  for (s in seq_len(steps)) {
    group_mask[, , 1L, s] <- (1 - t(same) * attend[, s]) * CHRONOS2_MASKED
  }
  anchor <- as.integer(rep((seq_len(rows) - 1L) * steps, each = n_out) +
                         rep(steps - n_out + seq_len(n_out) - 1L, rows))

  out <- zulm::zl_forward(runtime$cache, list(
    context = context_patches,
    future = future_patches,
    reg = rep(1L, rows),
    pos = seq_len(steps) - 1L,
    time_mask = time_mask,
    group_mask = group_mask,
    anchor = anchor
  ))$quantiles                                    # c(patch * Q, n_out * B)
  nq <- length(trained)
  block <- array(out, c(patch, nq, n_out, rows))   # [step in patch, q, patch, row]

  lapply(which(groups$target), function(i) {
    real <- matrix(aperm(block[, , , i, drop = FALSE], c(1, 3, 2, 4)), padded, nq)
    real <- sinh(real[seq_len(horizons[[i]]), , drop = FALSE]) * stats$scale[[i]] +
      stats$loc[[i]]
    chronos2_repair_crossing(real)[, matched, drop = FALSE]
  })
}

# Nothing constrains the quantile heads to be monotone, and they cross, most
# often on intermittent series: the reference returns them as they are, and
# the engine refuses a crossing forecast as a defect. Sorting each step over
# the whole trained grid, as the Toto port does, repairs that before the
# requested levels are taken; a step that does not cross is left as it is. A
# NaN is kept, last in its step, so the engine's finiteness check sees it.
# Rows are steps and columns the trained levels.
chronos2_repair_crossing <- function(real) {
  t(apply(real, 1L, sort, na.last = TRUE))
}

chronos2_zulm_runtime <- function(config, weights) {
  store <- chronos2_zulm_store(weights, config)
  build <- chronos2_zulm_build(store, config)
  list(store = store, cache = zulm::zl_graph_cache(build, store))
}
