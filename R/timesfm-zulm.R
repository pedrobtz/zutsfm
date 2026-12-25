# Portions derived from TimesFM, Copyright 2025 Google LLC.
# Translated and modified for R/zulm by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# TimesFM 2.5 on zulm's tensor runtime (zulm design §6.9, §7.9, D33, D34).
#
# A decoder-only transformer over 32-value patches that forecasts 128 values
# per pass and decodes longer horizons autoregressively. zulm holds the
# network, one graph per input shape, built once and cached: an encode graph
# for the context and a decode graph for each further 128-value block. The
# decode attends through a key-value cache held in state tensors (zulm D34),
# as the reference's fixed-size decode cache does. R keeps what the
# reference computes outside the network, on doubles (zulm D39): patching,
# the running statistics and the reversible normalisation, the decode loop
# and its feedback, the flip-invariance average, the quantile-crossing
# repair and the positivity clamp.
#
# Layouts are zulm's, feature-first and column-major: torch's (B, L, D) is
# c(D, L, B), and a torch weight [out, in] is the array c(in, out).

# The masks use the most negative float32, not -Inf, as the Chronos-2 port
# does. A query whose keys are all masked (a patch of padding) then averages
# its keys instead of dividing zero by zero, so its output stays finite; no
# real query attends to it, but its NaN would reach every later layer.
TIMESFM_MASKED <- -3.4028234663852886e38

# Patches a single graph run may hold. An encode over the full context keeps
# its scores, 16 heads of 508 by 508 per series, so this bounds a graph's
# memory at about 130 MB of scores whatever the batch.
TIMESFM_ZULM_TOKENS <- 4096L

timesfm_zulm_store <- function(weights, config) {
  spec <- timesfm_expected_state_spec(config)
  if (!is.list(weights) || is.null(names(weights))) {
    zuk_abort_checkpoint(
      "TimesFM requires a complete named state dict.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      expected = names(spec), actual = names(weights)
    )
  }
  missing <- setdiff(names(spec), names(weights))
  unexpected <- setdiff(names(weights), names(spec))
  if (length(missing) || length(unexpected)) {
    zuk_abort_checkpoint(
      c(
        "The TimesFM checkpoint tensor names do not match the pinned layout.",
        "x" = "Missing: {.val {missing}}.",
        "x" = "Unexpected: {.val {unexpected}}."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = if (length(missing)) missing[[1]] else unexpected[[1]],
      expected = names(spec), actual = names(weights)
    )
  }
  for (name in names(spec)) {
    value <- weights[[name]]
    if (inherits(value, "torch_tensor")) {
      zuk_abort_checkpoint(
        "TimesFM runs on zulm and reads arrays, not torch tensors.",
        model_id = config$model_id %||% NA_character_,
        revision = config$revision %||% NA_character_,
        tensor = name, expected = "arrays from zulm::zl_safetensors_read()",
        actual = "torch_tensor"
      )
    }
    # zulm reads a row-major [out, in] tensor as the array c(in, out)
    actual <- as.integer(if (is.null(dim(value))) length(value) else dim(value))
    expected <- rev(as.integer(spec[[name]]))
    if (!is.numeric(value) || !identical(actual, expected)) {
      zuk_abort_checkpoint(
        "Tensor {.val {name}} is incompatible with the pinned TimesFM layout.",
        model_id = config$model_id %||% NA_character_,
        revision = config$revision %||% NA_character_,
        tensor = name,
        expected = list(shape = rev(expected)),
        actual = list(shape = rev(actual))
      )
    }
  }

  p <- zulm::zl_params()
  put <- function(name, value) {
    if (length(dim(value)) <= 1L) value <- as.numeric(value)
    d <- if (is.null(dim(value))) length(value) else dim(value)
    zulm::zl_param(p, name, d, init = zulm::zl_init_zeros())
    zulm::zl_param_set(p, name, value)
  }
  model_dim <- as.integer(config$hidden_size)
  head_dim <- as.integer(config$head_dim)
  for (pre in c("tokenizer", "output_projection_point", "output_projection_quantiles")) {
    for (part in c("hidden_layer", "output_layer", "residual_layer")) {
      for (kind in c("weight", "bias")) {
        source <- paste(pre, part, kind, sep = ".")
        if (!is.null(weights[[source]])) put(source, weights[[source]])
      }
    }
  }
  # Softplus as torch computes it, linear above its threshold of 20.
  softplus <- function(x) ifelse(x > 20, x, log1p(exp(pmin(x, 20))))
  for (idx in seq_len(as.integer(config$num_hidden_layers)) - 1L) {
    l <- sprintf("stacked_xf.%d", idx)
    qkv <- weights[[paste0(l, ".attn.qkv_proj.weight")]]   # c(D, 3 * D): q, k, v
    for (i in 1:3) {
      put(paste0(l, ".attn.", c("q", "k", "v")[[i]]),
          qkv[, (i - 1L) * model_dim + seq_len(model_dim), drop = FALSE])
    }
    for (part in c("attn.out.weight", "attn.query_ln.scale", "attn.key_ln.scale",
                   "pre_attn_ln.scale", "post_attn_ln.scale", "pre_ff_ln.scale",
                   "post_ff_ln.scale", "ff0.weight", "ff1.weight")) {
      put(paste(l, part, sep = "."), weights[[paste(l, part, sep = ".")]])
    }
    # The reference's per-dimension query scale is fixed at inference:
    # softplus of the learned weight, over ln 2 sqrt(d).
    s <- as.numeric(weights[[paste0(l, ".attn.per_dim_scale.per_dim_scale")]])
    put(paste0(l, ".attn.pds"), 1.442695041 / sqrt(head_dim) * softplus(s))
  }
  p
}

# The key-value cache: two fixed-capacity states per layer, c(D, rows).
# A decoding call lays its series out in consecutive blocks of rows, one
# block per series. The capacity is the checkpoint's position budget in
# patches, 512, which is one series at full context and 105 MB in f32
# (zulm design §6.9). It is declared on the first decode, so a handle
# that only forecasts single blocks never holds it.
timesfm_zulm_ensure_cache <- function(runtime, config) {
  if (isTRUE(runtime$has_cache)) return(invisible(runtime))
  model_dim <- as.integer(config$hidden_size)
  for (idx in seq_len(as.integer(config$num_hidden_layers)) - 1L) {
    for (kind in c("kcache", "vcache")) {
      zulm::zl_state(runtime$store, sprintf("stacked_xf.%d.attn.%s", idx, kind),
                     c(model_dim, runtime$capacity))
    }
  }
  runtime$has_cache <- TRUE
  invisible(runtime)
}

# The network of the reference as a zulm graph. `input` holds: patches
# c(2 * patch, n, B), the normalised values over the padding mask; pos (i32,
# n * B), each token's rotary position; mask c(kv, n, 1, B), additive;
# anchor (i32, B), each series' last token. An encode that starts a decode
# also has cache_rows (i32, cap * B): its keys and values, padded to the
# call's capacity per series, are written to the cache. A decode step has
# new_rows (i32, n * B) instead: it writes its tokens' keys and values
# there, then attends over the first cap * B rows of the cache, read
# through the write so that the read follows it (zulm#106).
timesfm_zulm_build <- function(store, config) {
  p <- store
  model_dim <- as.integer(config$hidden_size)
  heads <- as.integer(config$num_attention_heads)
  head_dim <- as.integer(config$head_dim)
  eps <- as.numeric(config$rms_norm_eps %||% 1e-6)
  t <- function(name) zulm::zl_param_tensor(p, name)
  lin <- function(x, name) zulm::zl_crossprod(t(paste0(name, ".weight")), x)
  affine <- function(x, name) lin(x, name) + t(paste0(name, ".bias"))
  # hidden_layer -> silu -> output_layer, plus a linear skip from the input
  residual_block <- function(x, pre, bias) {
    f <- if (bias) affine else lin
    h <- zulm::zl_silu(f(x, paste0(pre, ".hidden_layer")))
    f(h, paste0(pre, ".output_layer")) + f(x, paste0(pre, ".residual_layer"))
  }
  norm <- function(x, name) zulm::zl_rms_norm(x, eps) * t(paste0(name, ".scale"))
  attention <- function(x, l, input) {
    n <- dim(x)[[2L]]
    b <- dim(x)[[3L]]
    project <- function(part) zulm::zl_crossprod(t(paste0(l, ".attn.", part)), x)
    # c(head_dim, heads, n * B): rotary on split halves, then the per-head
    # RMS norm; the cache holds keys after both, as the reference's does.
    by_head <- function(v) zulm::zl_reshape(v, c(head_dim, heads, n * b))
    rotate <- function(v) {
      zulm::zl_rope(by_head(v), input$pos, head_dim, base = 10000, mode = "half")
    }
    q <- norm(rotate(project("q")), paste0(l, ".attn.query_ln")) * t(paste0(l, ".attn.pds"))
    k <- norm(rotate(project("k")), paste0(l, ".attn.key_ln"))
    v <- project("v")
    # c(head_dim, len, heads, B), the layout of the score products
    as_sequence <- function(v, len) {
      zulm::zl_permute(zulm::zl_reshape(v, c(head_dim, heads, len, b)), c(1, 3, 2, 4))
    }
    flat <- function(v) zulm::zl_reshape(v, c(model_dim, n * b))
    cache <- function(kind) t(paste0(l, ".attn.", kind))
    if (!is.null(input$new_rows)) {
      cap <- dim(input$mask)[[1L]]
      kc <- zulm::zl_state_write(cache("kcache"), flat(k), input$new_rows)
      vc <- zulm::zl_state_write(cache("vcache"), flat(v), input$new_rows)
      keys <- as_sequence(zulm::zl_view(kc, c(model_dim, cap * b)), cap)
      values <- as_sequence(zulm::zl_view(vc, c(model_dim, cap * b)), cap)
    } else {
      keys <- as_sequence(k, n)
      values <- as_sequence(v, n)
      if (!is.null(input$cache_rows)) {
        # Every row this call will read is written now, the decode's slots
        # as zeros, so nothing a previous call left in the cache is read.
        cap <- dim(input$cache_rows)[[1L]] %/% b
        padded <- function(v) {
          v <- zulm::zl_reshape(v, c(model_dim, n, b))
          if (cap > n) v <- zulm::zl_pad(v, c(0, cap - n, 0))
          zulm::zl_reshape(v, c(model_dim, cap * b))
        }
        zulm::zl_state_write(cache("kcache"), padded(k), input$cache_rows)
        zulm::zl_state_write(cache("vcache"), padded(v), input$cache_rows)
      }
    }
    # Attention is unscaled: the per-dimension scale is already in q.
    s <- zulm::zl_crossprod(keys, as_sequence(q, n))         # c(kv, n, heads, B)
    a <- zulm::zl_softmax(s, mask = input$mask, scale = 1)
    o <- zulm::zl_crossprod(zulm::zl_permute(values, c(2, 1, 3, 4)), a)  # c(head_dim, n, heads, B)
    o <- zulm::zl_reshape(zulm::zl_permute(o, c(1, 3, 2, 4)), c(model_dim, n, b))
    lin(o, paste0(l, ".attn.out"))
  }
  layer <- function(x, l, input) {
    attended <- norm(attention(norm(x, paste0(l, ".pre_attn_ln")), l, input),
                     paste0(l, ".post_attn_ln")) + x
    h <- lin(zulm::zl_silu(lin(norm(attended, paste0(l, ".pre_ff_ln")), paste0(l, ".ff0"))),
             paste0(l, ".ff1"))
    norm(h, paste0(l, ".post_ff_ln")) + attended
  }
  function(input) {
    x <- residual_block(input$patches, "tokenizer", bias = TRUE)
    for (idx in seq_len(as.integer(config$num_hidden_layers)) - 1L) {
      x <- layer(x, sprintf("stacked_xf.%d", idx), input)
    }
    # Only the last token's forecast is read, so only it is projected.
    d <- dim(x)
    last <- zulm::zl_get_rows(zulm::zl_reshape(x, c(d[[1L]], d[[2L]] * d[[3L]])), input$anchor)
    out <- list(point = residual_block(last, "output_projection_point", bias = FALSE))
    if (is.null(input$new_rows)) {
      out$quantiles <- residual_block(last, "output_projection_quantiles", bias = FALSE)
    }
    out
  }
}

timesfm_zulm_runtime <- function(config, weights) {
  store <- timesfm_zulm_store(weights, config)
  runtime <- new.env(parent = emptyenv())
  runtime$store <- store
  runtime$capacity <- as.integer(config$context_length) %/% as.integer(config$patch_length)
  runtime$has_cache <- FALSE
  runtime$cache <- zulm::zl_graph_cache(timesfm_zulm_build(store, config), store)
  runtime
}

# patches c(2 * patch, n, B): the values, then 1 where a value is padding.
timesfm_zulm_patches <- function(normed, padding, patch) {
  b <- nrow(normed)
  n <- ncol(normed) %/% patch
  out <- array(0, c(2L * patch, n, b))
  out[seq_len(patch), , ] <- array(t(normed), c(patch, n, b))
  out[patch + seq_len(patch), , ] <- array(t(padding * 1), c(patch, n, b))
  out
}

# The reference's attention mask, additive: query i (counted over every
# patch so far, padding included) sees key j when j <= i and key j is not a
# patch of padding, which comes first.
timesfm_zulm_mask <- function(kv, queries, num_masked) {
  b <- length(num_masked)
  keys <- seq_len(kv) - 1L
  causal <- outer(keys, queries, `<=`)
  mask <- array(0, c(kv, length(queries), 1L, b))
  for (i in seq_len(b)) {
    mask[, , 1L, i] <- ifelse(causal & keys >= num_masked[[i]], 0, TIMESFM_MASKED)
  }
  mask
}

# One graph input set for `n` tokens per series that start at patch index
# `next_index`; positions skip each series' patches of padding.
timesfm_zulm_inputs <- function(patches, next_index, num_masked, kv) {
  n <- dim(patches)[[2L]]
  b <- dim(patches)[[3L]]
  queries <- next_index + seq_len(n) - 1L
  list(
    patches = patches,
    pos = as.integer(rep(queries, b) - rep(num_masked, each = n)),
    mask = timesfm_zulm_mask(kv, queries, num_masked),
    anchor = as.integer((seq_len(b) - 1L) * n + n - 1L)
  )
}

# The decode of the reference (`decode()`), for rows of `values` padded on
# the left with `padding` TRUE. Returns, per series, the context's 128-value
# output block followed by each decoded block, and the context's 1024-value
# quantile head, all de-normalised and with every output channel.
# `cache = FALSE` re-encodes the whole sequence at each step instead of
# reading the key-value cache: an oracle for the cache, not a mode to use.
timesfm_zulm_decode <- function(runtime, values, padding, horizon, config, cache = TRUE) {
  patch <- as.integer(config$patch_length)
  point_horizon <- as.integer(config$horizon_length)
  quantile_horizon <- as.integer(config$quantile_horizon_length)
  outputs <- length(config$quantiles) + 1L
  median_channel <- timesfm_channel_layout(config)$median_channel
  per_output <- point_horizon %/% patch
  steps <- (as.integer(horizon) - 1L) %/% point_horizon
  n <- ncol(values) %/% patch
  b <- nrow(values)

  stats <- timesfm_running_stats(values, !padding, patch)
  normed <- timesfm_revin(values, stats, patch)
  normed[padding] <- 0
  patches <- timesfm_zulm_patches(normed, padding, patch)
  # A patch is padding when its last value is, as in the reference.
  num_masked <- as.integer(rowSums(padding[, seq(patch, ncol(padding), by = patch), drop = FALSE]))
  denormalise <- function(out, mu, sigma) {
    out <- matrix(out, ncol = length(mu))
    sweep(sweep(out, 2L, sigma, `*`), 2L, mu, `+`)
  }
  as_blocks <- function(m, len) {
    lapply(seq_len(ncol(m)), function(i) t(matrix(m[, i], outputs, len)))
  }

  cap <- n + steps * per_output
  per_chunk <- max(1L, if (steps > 0L && cache) {
    runtime$capacity %/% cap
  } else {
    TIMESFM_ZULM_TOKENS %/% n
  })
  if (steps > 0L && cache) timesfm_zulm_ensure_cache(runtime, config)
  chunks <- split(seq_len(b), ceiling(seq_len(b) / per_chunk))

  point <- vector("list", b)
  quantiles <- vector("list", b)
  for (rows in chunks) {
    zuk_check_user_interrupt()
    m <- length(rows)
    input <- timesfm_zulm_inputs(patches[, , rows, drop = FALSE], 0L, num_masked[rows], n)
    if (steps > 0L && cache) input$cache_rows <- seq_len(cap * m) - 1L
    out <- zulm::zl_forward(runtime$cache, input)
    last <- denormalise(out$point, stats$mu[rows], stats$sigma[rows])
    q <- denormalise(out$quantiles, stats$mu[rows], stats$sigma[rows])
    blocks <- as_blocks(last, point_horizon)
    quantiles[rows] <- as_blocks(q, quantile_horizon)

    sequence <- patches[, , rows, drop = FALSE]
    current <- list(n = stats$n[rows], mu = stats$mu[rows], sigma = stats$sigma[rows])
    for (step in seq_len(steps)) {
      zuk_check_user_interrupt()
      fed <- t(last[seq(median_channel, by = outputs, length.out = point_horizon), , drop = FALSE])
      observed <- matrix(TRUE, m, point_horizon)
      new_stats <- timesfm_running_stats(fed, observed, patch, current)
      current <- new_stats[c("n", "mu", "sigma")]
      new_patches <- timesfm_zulm_patches(
        timesfm_revin(fed, new_stats, patch), !observed, patch
      )
      filled <- n + (step - 1L) * per_output
      if (cache) {
        input <- timesfm_zulm_inputs(new_patches, filled, num_masked[rows], cap)
        input$new_rows <- as.integer(rep(filled + seq_len(per_output) - 1L, m) +
                                       rep((seq_len(m) - 1L) * cap, each = per_output))
      } else {
        grown <- array(0, c(dim(sequence)[[1L]], filled + per_output, m))
        grown[, seq_len(filled), ] <- sequence
        grown[, filled + seq_len(per_output), ] <- new_patches
        sequence <- grown
        input <- timesfm_zulm_inputs(sequence, 0L, num_masked[rows], filled + per_output)
      }
      out <- zulm::zl_forward(runtime$cache, input)
      last <- denormalise(out$point, new_stats$mu, new_stats$sigma)
      blocks <- Map(rbind, blocks, as_blocks(last, point_horizon))
    }
    point[rows] <- blocks
  }
  list(point = point, quantiles = quantiles)
}

