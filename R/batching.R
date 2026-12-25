# Batched panel inference and device placement.
#
# This module is the single choke point through which every architecture is
# executed, so context truncation, batching, and device selection live in one
# place rather than being re-implemented per model. The stub runs series-by-
# series via `predict_fn`; native architectures supply a vectorised
# `predict_batch_fn` and are fed in chunks of `batch_size`.

# Default batch size, overridable with `options(zuk.batch_size = ...)`.
zuk_default_batch_size <- function() {
  as.integer(getOption("zuk.batch_size", 64L))
}

# A device string zutsfm can run on. zulm is CPU-only until it has a GPU
# backend, so only "auto" and "cpu" are valid.
is_valid_device <- function(device) {
  length(device) == 1L && is.character(device) && !is.na(device) &&
    grepl("^(auto|cpu)$", device)
}

# A GPU spelling, as R torch named them. It is refused with its own message:
# the request is well formed, but no backend serves it.
is_gpu_device <- function(device) {
  length(device) == 1L && is.character(device) && !is.na(device) &&
    grepl("^(mps|cuda(:[0-9]+)?)$", device)
}

#' Resolve a compute device
#'
#' Returns the device a model runs on. Every model runs on zulm, which is
#' CPU-only until it has a GPU backend, so `"auto"` (the default, overridable
#' with `options(zuk.device = ...)`) and `"cpu"` both resolve to `"cpu"`. Any
#' other request, a GPU such as `"cuda"` or `"mps"` included, fails with a
#' classed `zuk_error_device` before a model is loaded.
#'
#' @param device `"auto"`, `"cpu"`, or `NULL` to read the `zuk.device`
#'   option.
#' @return `"cpu"`.
#' @export
#' @examples
#' zuk_resolve_device()
#'
#' # A GPU request is a recoverable, classed error.
#' tryCatch(zuk_resolve_device("cuda"), zuk_error_device = function(e) {
#'   e$requested_device
#' })
zuk_resolve_device <- function(device = NULL) {
  device <- device %||% getOption("zuk.device", "auto")
  if (is_gpu_device(device)) {
    zuk_abort_device(c(
      "Device {.val {device}} is not available.",
      "i" = "zutsfm runs on zulm, which has no GPU backend yet.",
      "i" = "Use {.val cpu}, or {.code NULL} for the default."
    ), requested_device = device)
  }
  if (!is_valid_device(device)) {
    zuk_abort_device(c(
      "Invalid {.arg device}: {.val {device}}.",
      "i" = "Use {.val auto} or {.val cpu}."
    ), requested_device = device)
  }
  "cpu"
}

# An explicit, testable interrupt boundary between units of work.
#
# This does not itself poll for an interrupt: R delivers pending interrupts at
# its own evaluation-loop boundaries, which is what makes a long batched run
# interruptible between chunks. What this function guarantees is the
# boundary's *placement* --- and the option hook lets tests drive a condition
# through it deterministically, to prove interrupts are neither swallowed nor
# rewrapped as engine errors and that no partial forecast escapes.
zuk_check_user_interrupt <- function() {
  hook <- getOption("zuk.interrupt_check", NULL)
  if (is.function(hook)) hook()
  invisible(NULL)
}

# The largest finite float32. Every architecture computes in float32, so a
# finite double beyond it would become infinite inside the forward pass.
zuk_float32_max <- 3.4028234663852886e38

# Validate and clean the contexts. Returns them with NA omitted and truncated
# to `max_context`, and records in the attribute "gapped" which rows had an NA
# after their first observation: that is harmless for a row forecast alone,
# but not for a grouped task, whose rows are aligned on their last value.
validate_batch_contexts <- function(contexts, model, call = rlang::caller_env()) {
  if (!is.list(contexts)) {
    zuk_abort_capability(
      "{.arg contexts} must be a list of numeric history vectors.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "context",
      requested = class(contexts),
      supported = "list of finite numeric vectors",
      call = call
    )
  }
  labels <- names(contexts) %||% rep("", length(contexts))
  labels <- ifelse(is.na(labels) | !nzchar(labels), seq_along(contexts),
                   paste0('"', labels, '"'))
  gapped <- logical(length(contexts))
  out <- lapply(seq_along(contexts), function(i) {
    ctx <- contexts[[i]]
    label <- labels[[i]]
    if (!is.numeric(ctx) || !is.null(dim(ctx))) {
      zuk_abort_capability(
        "Context {label} must be a numeric vector.",
        model_id = model$model_id,
        revision = model$revision,
        capability = "context",
        requested = class(ctx),
        supported = "finite numeric vector",
        call = call
      )
    }
    ctx <- as.numeric(ctx)
    if (any(is.infinite(ctx))) {
      zuk_abort_capability(
        "Context {label} contains an infinite value.",
        model_id = model$model_id,
        revision = model$revision,
        capability = "context",
        requested = ctx,
        supported = "finite observations; NA values are omitted",
        call = call
      )
    }
    beyond <- is.finite(ctx) & abs(ctx) > zuk_float32_max
    if (any(beyond)) {
      zuk_abort_capability(
        c(
          "Context {label} contains a value beyond the float32 range.",
          "i" = "Models compute in float32, where it would be infinite; rescale the series."
        ),
        model_id = model$model_id,
        revision = model$revision,
        capability = "context",
        requested = ctx[beyond],
        supported = c(-zuk_float32_max, zuk_float32_max),
        call = call
      )
    }
    observed <- !is.na(ctx)
    if (!any(observed)) {
      zuk_abort_capability(
        "Context {label} has no observed values.",
        model_id = model$model_id,
        revision = model$revision,
        capability = "context",
        requested = ctx,
        supported = "at least one finite observation",
        call = call
      )
    }
    # Every route dates a forecast from the series' last index row, so one
    # made from an earlier observation would be misdated.
    if (!observed[[length(ctx)]]) {
      zuk_abort_capability(
        c(
          "Context {label} ends with a missing value.",
          "i" = "A forecast is dated from the last row, so the last value must be observed.",
          "i" = "Drop the trailing missing rows, or fill them."
        ),
        model_id = model$model_id,
        revision = model$revision,
        capability = "context",
        requested = sum(cumsum(rev(observed)) == 0L),
        supported = "an observed last value; leading and interior NA are omitted",
        call = call
      )
    }
    gapped[[i]] <<- !all(observed[seq.int(which.max(observed), length(ctx))])
    ctx <- ctx[observed]
    if (length(ctx) > model$capabilities$max_context) {
      ctx <- utils::tail(ctx, model$capabilities$max_context)
    }
    ctx
  })
  attr(out, "gapped") <- gapped
  out
}

validate_quantile_matrix <- function(x, h, quantile_levels, model,
                                     call = rlang::caller_env()) {
  expected <- c(as.integer(h), length(quantile_levels))
  if (!is.matrix(x) || !is.numeric(x) || !identical(dim(x), expected)) {
    actual <- if (is.matrix(x)) dim(x) else class(x)
    zuk_abort_contract(
      c(
        "An architecture returned an invalid forecast matrix.",
        "x" = "Expected a numeric matrix with dimensions {.val {expected}}.",
        "i" = "Received {.val {actual}}."
      ),
      architecture = model$architecture,
      model_id = model$model_id,
      contract = "predict return shape",
      expected = expected,
      actual = actual,
      call = call
    )
  }
  if (any(!is.finite(x))) {
    zuk_abort_contract(
      "An architecture returned non-finite forecast values.",
      architecture = model$architecture,
      model_id = model$model_id,
      contract = "finite forecasts",
      expected = "all finite values",
      actual = sum(!is.finite(x)),
      call = call
    )
  }
  if (ncol(x) > 1L && any(apply(x, 1L, function(row) any(diff(row) < 0)))) {
    zuk_abort_contract(
      "An architecture returned crossing predictive quantiles.",
      architecture = model$architecture,
      model_id = model$model_id,
      contract = "monotone quantiles",
      expected = "non-decreasing values across quantile levels",
      actual = x,
      call = call
    )
  }
  x
}

# ---- grouped inputs (contract 1.1) ------------------------------------------

# Validate the `groups` record against the request and the architecture's
# declared capabilities. Everything here is refused before any tensor work, so
# an unsupported task costs nothing.
validate_groups <- function(groups, contexts, horizons, model,
                            gapped = logical(length(contexts)),
                            call = rlang::caller_env()) {
  caps <- model$capabilities
  n <- length(contexts)
  refuse <- function(message, capability, requested, supported) {
    zuk_abort_capability(message, model_id = model$model_id,
                         revision = model$revision, capability = capability,
                         requested = requested, supported = supported,
                         call = call)
  }
  # A request for a channel the model lacks, as for any other capability: the
  # caller can drop the covariates or groups, or choose another model.
  if (!zuk_supports_groups(model)) {
    refuse(
      c(
        "This model does not accept covariates or grouped series.",
        "i" = "Its architecture targets contract {format(model$contract_version)}; grouped inputs need 1.1.0."
      ),
      "groups", format(model$contract_version), "contract_version >= 1.1.0"
    )
  }
  if (!is.list(groups) || !all(c("id", "target") %in% names(groups))) {
    refuse("{.arg groups} must be a list with {.field id} and {.field target}.",
           "groups", names(groups), c("id", "target", "future"))
  }
  groups$future <- groups$future %||% vector("list", n)
  lengths_ok <- c(id = length(groups$id), target = length(groups$target),
                  future = length(groups$future)) == n
  if (!all(lengths_ok)) {
    refuse("Every {.arg groups} field must have one entry per context.",
           "groups", names(lengths_ok)[!lengths_ok], n)
  }
  if (!is.logical(groups$target) || anyNA(groups$target)) {
    refuse("{.field target} must be a non-missing logical vector.",
           "groups", class(groups$target), "logical")
  }
  if (anyNA(groups$id)) {
    refuse("{.field id} must not contain missing values.", "groups", groups$id,
           "one non-missing label per context")
  }

  ids <- as.character(groups$id)
  has_future <- !vapply(groups$future, is.null, logical(1))
  if (any(!groups$target) && !isTRUE(caps$past_covariates) &&
      !isTRUE(caps$future_covariates)) {
    refuse("This model does not accept covariate rows.", "past_covariates",
           sum(!groups$target), 0L)
  }
  if (any(!groups$target & !has_future) && !isTRUE(caps$past_covariates)) {
    refuse("This model does not accept past-only covariates.",
           "past_covariates", sum(!groups$target & !has_future), 0L)
  }
  if (any(has_future) && !isTRUE(caps$future_covariates)) {
    refuse("This model does not accept future-known covariates.",
           "future_covariates", sum(has_future), 0L)
  }
  if (any(has_future & groups$target)) {
    refuse("A target row cannot carry known future values.", "groups",
           which(has_future & groups$target), "future values on covariate rows only")
  }
  targets_per_task <- tapply(groups$target, ids, sum)
  if (any(targets_per_task == 0L)) {
    refuse("Every task must contain at least one target row.", "groups",
           names(targets_per_task)[targets_per_task == 0L], "one or more targets")
  }
  if (any(targets_per_task > 1L) && !isTRUE(caps$multivariate)) {
    refuse("This model forecasts one target per task.", "multivariate",
           max(targets_per_task), 1L)
  }
  # The future window is shared within a task, so its rows must agree on it.
  spread <- tapply(as.integer(horizons), ids, function(h) length(unique(h)))
  if (any(spread > 1L)) {
    refuse("Rows in a task must share one horizon.", "horizon",
           names(spread)[spread > 1L], "one horizon per task")
  }
  wrong <- which(has_future & vapply(seq_len(n), function(i) {
    !is.null(groups$future[[i]]) &&
      length(groups$future[[i]]) != as.integer(horizons)[[i]]
  }, logical(1)))
  if (length(wrong)) {
    refuse("Known future values must be exactly as long as the horizon.",
           "future_covariates", wrong, "length(future[[i]]) == horizons[[i]]")
  }
  # Rows are aligned on their last value, so an NA omitted after a row's first
  # observation shifts its earlier values against the other rows of its task.
  # Leading NA keep the alignment. A one-row task has nothing to misalign.
  rows_per_task <- table(ids)[ids]
  shifted <- which(gapped & rows_per_task > 1L)
  if (length(shifted)) {
    refuse(
      c(
        "A grouped task has a missing value after a row's first observation.",
        "i" = "Its rows are aligned on their last value, so omitting it would shift the row.",
        "i" = "Fill the gap, or trim the rows to start after it."
      ),
      "context", shifted, "no NA after a row's first observation in a grouped task"
    )
  }
  groups$id <- ids
  groups
}

# Chunk whole tasks rather than rows: a task's rows are attended together, so
# splitting one across batches would change the answer.
group_chunks <- function(ids, batch_size) {
  tasks <- split(seq_along(ids), factor(ids, levels = unique(ids)))
  chunks <- list()
  current <- integer()
  for (task in tasks) {
    if (length(current) && length(current) + length(task) > batch_size) {
      chunks[[length(chunks) + 1L]] <- current
      current <- integer()
    }
    current <- c(current, task)
  }
  if (length(current)) chunks[[length(chunks) + 1L]] <- current
  chunks
}

# Run one call into an architecture. A zulm store does not survive
# serialisation, so a handle restored with readRDS() fails on its first
# forward pass; that is the caller's to fix, by loading the model again.
zuk_call_architecture <- function(model, expr, call = rlang::caller_env()) {
  tryCatch(expr, zulm_stale_error = function(e) {
    zuk_abort_capability(
      c(
        "This model handle is no longer valid.",
        "x" = "Its zulm tensors did not survive {.fn saveRDS} or a saved R session.",
        "i" = "Load the model again with {.fn zuk_pretrained}."
      ),
      model_id = model$model_id,
      revision = model$revision,
      capability = "model_handle",
      requested = "a handle restored from a saved session",
      supported = "a handle loaded in this session",
      call = call
    )
  })
}

subset_groups <- function(groups, index) {
  list(id = groups$id[index], target = groups$target[index],
       future = groups$future[index])
}

#' Run a model over many series in batches
#'
#' Omits missing values, truncates each context to the model's `max_context`,
#' then evaluates the model. A context whose last value is missing is refused,
#' since a forecast is dated from the last row. Returns a list, aligned to `contexts`, of `h x length(quantile_levels)`
#' predictive-quantile matrices.
#'
#' @param model A `zuk_model`.
#' @param contexts A list of numeric context vectors (oldest first).
#' @param horizons A list/vector of per-series integer horizons.
#' @param quantile_levels Numeric vector of quantile levels.
#' @param batch_size Series per batch for vectorised models; defaults to
#'   `getOption("zuk.batch_size", 64L)`.
#' @param device Device string; resolved via [zuk_resolve_device()].
#' @param groups Optional grouped-input record for architectures written
#'   against contract 1.1 or later: a list of `id`, `target`, and `future`, each
#'   with one entry per context. See `?`[zuk-architecture-contract]. When
#'   supplied, one matrix is returned per **target** row; when `NULL`, every row
#'   is a target and the result aligns to `contexts` as it always has.
#' @return A list of quantile matrices.
#' @export
#' @examples
#' model <- zuk_pretrained("stub")
#'
#' # Two series of different lengths, each with its own horizon.
#' quantiles <- zuk_run_batches(
#'   model,
#'   contexts = list(cumsum(rep(1, 40)), cumsum(rep(2, 25))),
#'   horizons = c(3L, 5L),
#'   quantile_levels = c(0.1, 0.5, 0.9)
#' )
#' lengths(quantiles)
#' quantiles[[1]]
#'
#' zuk_unload("stub")
zuk_run_batches <- function(model, contexts, horizons, quantile_levels,
                             batch_size = NULL, device = NULL, groups = NULL) {
  if (!inherits(model, "zuk_model")) {
    zuk_abort_contract(
      "{.arg model} must be a {.cls zuk_model}.",
      contract = "engine input",
      expected = "zuk_model",
      actual = class(model)
    )
  }
  caps <- model$capabilities
  contexts <- validate_batch_contexts(contexts, model)
  gapped <- attr(contexts, "gapped")
  attr(contexts, "gapped") <- NULL
  raw_horizons <- unlist(horizons, use.names = FALSE)
  n <- length(contexts)
  if (n == 0L) {
    return(list())
  }
  if (length(raw_horizons) != n) {
    zuk_abort_capability(
      "{.arg horizons} must contain one value per context.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "horizon",
      requested = length(raw_horizons),
      supported = n
    )
  }
  check_horizon(caps, raw_horizons, model$model_id, model$revision)
  horizons <- as.integer(raw_horizons)
  quantile_levels <- check_quantile_levels(
    caps, quantile_levels, model$model_id, model$revision
  )
  batch_size <- batch_size %||% zuk_default_batch_size()
  if (length(batch_size) != 1L || !is.numeric(batch_size) || is.na(batch_size) ||
      !is.finite(batch_size) || batch_size <= 0 || batch_size != floor(batch_size) ||
      batch_size > .Machine$integer.max) {
    zuk_abort_capability(
      "{.arg batch_size} must be one positive integer.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "batch_size",
      requested = batch_size,
      supported = "one positive integer"
    )
  }
  batch_size <- as.integer(batch_size)
  device <- zuk_resolve_device(device %||% model$device)

  if (!is.null(groups)) {
    groups <- validate_groups(groups, contexts, horizons, model, gapped)
  } else if (zuk_supports_groups(model)) {
    # A contract-1.1 architecture always receives a `groups` record, so it has
    # one signature rather than two. An ungrouped request is the degenerate
    # case: every row its own task, every row a target.
    groups <- list(id = as.character(seq_len(n)),
                   target = rep(TRUE, n),
                   future = vector("list", n))
  }

  if (is.function(model$predict_batch_fn)) {
    out <- vector("list", n)
    chunks <- if (is.null(groups)) {
      split(seq_len(n), (seq_len(n) - 1L) %/% batch_size)
    } else {
      group_chunks(groups$id, batch_size)
    }
    for (g in chunks) {
      zuk_check_user_interrupt()
      res <- zuk_call_architecture(model, if (is.null(groups)) {
        model$predict_batch_fn(contexts[g], horizons[g], quantile_levels,
                               device = device)
      } else {
        model$predict_batch_fn(contexts[g], horizons[g], quantile_levels,
                               device = device, groups = subset_groups(groups, g))
      })
      # A grouped call answers for its target rows only.
      if (!is.null(groups)) g <- g[groups$target[g]]
      if (!is.list(res) || length(res) != length(g)) {
        zuk_abort_contract(
          "The model's batch function returned an invalid result collection.",
          architecture = model$architecture,
          model_id = model$model_id,
          contract = "predict_batch return length",
          expected = length(g),
          actual = if (is.list(res)) length(res) else class(res)
        )
      }
      res <- lapply(seq_along(g), function(i) {
        validate_quantile_matrix(
          res[[i]], horizons[[g[[i]]]], quantile_levels, model
        )
      })
      out[g] <- res
    }
    if (!is.null(groups)) out <- out[groups$target]
    out
  } else {
    if (!is.null(groups) && !all(groups$target)) {
      zuk_abort_contract(
        c(
          "Covariate rows need a batch forward pass.",
          "i" = "This architecture supplies only {.code predict_fn}, which forecasts one series."
        ),
        architecture = model$architecture,
        model_id = model$model_id,
        contract = "grouped inputs",
        expected = "predict_batch_fn",
        actual = "predict_fn only"
      )
    }
    lapply(seq_len(n), function(i) {
      zuk_check_user_interrupt()
      validate_quantile_matrix(
        zuk_call_architecture(
          model, model$predict_fn(contexts[[i]], horizons[[i]], quantile_levels)
        ),
        horizons[[i]], quantile_levels, model
      )
    })
  }
}
