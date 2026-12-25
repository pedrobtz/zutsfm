# ADAPTER: tidymodels. Not part of the engine core.
#
# The engine contract is `predict_fn(context, h, quantile_levels)` -> quantile
# matrix (see ?`zuk-architecture-contract`). This file is one of several
# optional surfaces onto it; hardhat and parsnip are Suggests, and the engine
# works fully without them. Peers: as_fable.zuk_forecast() for the tidyverts,
# and forecast.zuk_model() for plain data frames and tsibbles.
#
# For a zero-shot foundation model, "fitting" binds the loaded model to a panel
# of history: it validates the request against the model's capabilities and
# stores each series' observed values. `predict()` then forecasts the horizons
# implied by `new_data` and returns a tidymodels-conformant data frame,
# row-aligned to `new_data`.
#
# There is deliberately no hardhat mold here. A zero-shot model consumes no
# predictors, so a blueprint would describe columns nothing reads, and forging
# `new_data` through it would demand training predictors the caller has no
# reason to supply at forecast time. Keeping it out means `zuk_fit()` needs no
# optional dependency at all.

#' Fit (bind) a foundation model to training history
#'
#' @param x A `formula` or a `data.frame`.
#' @param ... Passed to methods.
#' @return A `zuk_fit` object.
#' @export
#' @examples
#' model <- zuk_pretrained("stub")
#' train <- data.frame(
#'   store = rep(c("a", "b"), each = 40),
#'   day   = rep(1:40, 2),
#'   sales = c(cumsum(rep(2, 40)) + 100, cumsum(rep(1, 40)) + 50)
#' )
#'
#' # Formula interface: the left-hand side names the target series.
#' fit <- zuk_fit(sales ~ ., data = train, model = model,
#'                 index = "day", id = "store")
#' fit
#'
#' # Or name the columns directly.
#' zuk_fit(train, model = model, target = "sales", index = "day", id = "store")
#'
#' zuk_unload("stub")
zuk_fit <- function(x, ...) {
  UseMethod("zuk_fit")
}

#' @param data Training data: one row per (series, time) with the target,
#'   a time `index` column, and an optional series `id` column.
#' @param model A `zuk_model` from [zuk_pretrained()].
#' @param index,id Column names of the time index and (optional) series id.
#' @param quantile_levels Numeric vector of quantile levels to forecast.
#' @rdname zuk_fit
#' @export
zuk_fit.formula <- function(x, data, model, index, id = NULL,
                             quantile_levels = c(0.1, 0.5, 0.9), ...) {
  if (!inherits(model, "zuk_model")) {
    zuk_abort_contract(
      "{.arg model} must be a {.cls zuk_model} (see {.fn zuk_pretrained}).",
      contract = "fit input",
      expected = "zuk_model",
      actual = class(model)
    )
  }
  targets <- all.vars(rlang::f_lhs(x))
  # Pre-flight: reject multivariate targets before any work if unsupported.
  check_capabilities(model$capabilities, multivariate = length(targets) > 1)
  if (length(targets) != 1L) {
    zuk_abort_capability(
      "Contract v1 supports exactly one target column; got {length(targets)}.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "multivariate",
      requested = length(targets),
      supported = 1L
    )
  }
  zuk_fit_data_frame(data, model, target = targets, index = index, id = id,
                      quantile_levels = quantile_levels)
}

#' @param target Column name of the target series (data.frame method).
#' @rdname zuk_fit
#' @export
zuk_fit.data.frame <- function(x, model, target, index, id = NULL,
                                quantile_levels = c(0.1, 0.5, 0.9), ...) {
  zuk_fit_data_frame(x, model, target = target, index = index, id = id,
                      quantile_levels = quantile_levels)
}

zuk_fit_data_frame <- function(data, model, target, index, id,
                                quantile_levels) {
  if (!inherits(model, "zuk_model")) {
    zuk_abort_contract(
      "{.arg model} must be a {.cls zuk_model} (see {.fn zuk_pretrained}).",
      contract = "fit input",
      expected = "zuk_model",
      actual = class(model)
    )
  }
  quantile_levels <- check_quantile_levels(
    model$capabilities,
    quantile_levels,
    model$model_id,
    model$revision
  )
  fields <- list(target = target, index = index)
  if (!is.null(id)) fields$id <- id
  invalid <- vapply(
    fields,
    function(name) length(name) != 1L || !is.character(name) ||
      is.na(name) || !nzchar(name),
    logical(1)
  )
  if (any(invalid)) {
    zuk_abort_capability(
      "Column arguments must each name exactly one column.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "input_columns",
      requested = fields[invalid],
      supported = names(data)
    )
  }
  required <- c(target, index, id)
  missing <- setdiff(required, names(data))
  if (length(missing)) {
    zuk_abort_capability(
      "Column{?s} {.val {missing}} not found in {.arg data}.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "input_columns",
      requested = missing,
      supported = names(data)
    )
  }

  y <- data[[target]]
  if (!is.numeric(y)) {
    zuk_abort_capability(
      "Target {.val {target}} must be numeric; got {.cls {class(y)}}.",
      model_id = model$model_id,
      revision = model$revision,
      capability = "target_type",
      requested = class(y),
      supported = "numeric"
    )
  }

  # Synthesise a single series id when none is supplied.
  if (is.null(id)) {
    id <- ".series"
    data[[id]] <- ".series"
  }
  # Series are keyed by label, never by factor level code: predict() looks
  # histories up by name, and a factor index into a list silently resolves by
  # code instead. Normalising here keeps fit and predict in the same key space.
  data[[id]] <- as.character(data[[id]])
  data <- data[order(data[[id]], data[[index]]), , drop = FALSE]
  histories <- split(as.numeric(data[[target]]), data[[id]])
  # Each series' training index, so predict() can place a new_data row on that
  # series' own future grid: its last value and its spacing.
  indices <- split(data[[index]], data[[id]])

  structure(
    list(
      model           = model,
      target          = target,
      index           = index,
      id              = id,
      quantile_levels = quantile_levels,
      histories       = histories,
      indices         = indices
    ),
    class = "zuk_fit"
  )
}

#' @export
print.zuk_fit <- function(x, ...) {
  cli::cli_text("{.cls zuk_fit} ({.val {x$model$architecture}})")
  cli::cli_text("target {.val {x$target}} over {.val {length(x$histories)}} series")
  invisible(x)
}

#' Forecast from a fitted foundation model
#'
#' Returns a tidymodels-conformant data frame with one row per row of
#' `new_data` (same order): `.pred` (point), `.pred_lower`, `.pred_upper`, and
#' one `.pred_qXX` column per fitted quantile level, where `XX` is the level as
#' a percentage (`0.1` becomes `.pred_q10`). Levels finer than a whole percent
#' carry the extra digits after an underscore (`0.025` becomes `.pred_q02_5`),
#' so no two levels can ever map to the same column.
#'
#' @param object A `zuk_fit`.
#' @param new_data Future rows to forecast: the `index` (and `id`) columns that
#'   were used at fit time. Each row is forecast at the step its index names,
#'   counted from the end of that series' training index along the training
#'   spacing, so rows need not be contiguous. A row at or before the end of
#'   training, off that spacing, or repeating a series and index value is
#'   refused with a `zuk_error_capability`.
#' @param ... Unused.
#' @return A `data.frame` of predictions row-aligned to `new_data`.
#' @export
#' @examples
#' model <- zuk_pretrained("stub")
#' train <- data.frame(
#'   store = rep(c("a", "b"), each = 40),
#'   day   = rep(1:40, 2),
#'   sales = c(cumsum(rep(2, 40)) + 100, cumsum(rep(1, 40)) + 50)
#' )
#' fit <- zuk_fit(sales ~ ., data = train, model = model,
#'                 index = "day", id = "store")
#'
#' # One row of predictions per row of `new_data`, in that same order.
#' future <- data.frame(store = c("b", "a", "b"), day = c(41L, 41L, 42L))
#' predict(fit, new_data = future)
#'
#' zuk_unload("stub")
predict.zuk_fit <- function(object, new_data, ...) {
  index <- object$index
  id <- object$id
  if (!index %in% names(new_data)) {
    zuk_abort_capability(
      "Column {.val {index}} not found in {.arg new_data}.",
      model_id = object$model$model_id,
      revision = object$model$revision,
      capability = "input_columns",
      requested = index,
      supported = names(new_data)
    )
  }
  nd <- as.data.frame(new_data)
  if (!id %in% names(nd)) {
    nd[[id]] <- ".series"
  }
  # See zuk_fit_data_frame(): keys are labels. Without this, a factor `id`
  # column --- anything that has been through droplevels() or subset() --- makes
  # `object$histories[ids]` select by level code, which either forecasts the
  # wrong series or fails several frames down with an error about horizons.
  nd[[id]] <- as.character(nd[[id]])

  # Every series in new_data must have a fitted history to condition on.
  novel <- setdiff(unique(nd[[id]]), names(object$histories))
  if (length(novel)) {
    zuk_abort_capability(c(
      "No fitted history for series {.val {novel}}.",
      "i" = "Every series in {.arg new_data} must appear in the training data."
    ),
    model_id = object$model$model_id,
    revision = object$model$revision,
    capability = "series_history",
    requested = novel,
    supported = names(object$histories))
  }

  # A row is forecast at the step its index names, not at its rank: the k-th
  # row used to get step k whatever its index, so a gap between training and
  # new_data was scored against the wrong steps.
  duplicated_rows <- duplicated(nd[c(id, index)])
  if (any(duplicated_rows)) {
    zuk_abort_capability(
      "{.arg new_data} has more than one row for some series and index value.",
      model_id = object$model$model_id,
      revision = object$model$revision,
      capability = "index_duplicates",
      requested = sum(duplicated_rows),
      supported = "one row per series and index value"
    )
  }

  ids <- sort(unique(nd[[id]]))
  step <- integer(nrow(nd))
  future_index <- stats::setNames(vector("list", length(ids)), ids)
  for (key in ids) {
    rows <- which(nd[[id]] == key)
    placed <- place_on_grid(object, key, nd[[index]][rows])
    step[rows] <- placed$step
    future_index[[key]] <- placed$grid
  }

  fc <- zuk_infer(
    object$model,
    histories = object$histories[ids],
    future_index = future_index,
    quantile_levels = object$quantile_levels,
    key_name = id,
    index_name = index,
    target = object$target
  )

  # The forecast holds each series' steps 1..h in `ids` order.
  horizons <- lengths(future_index)
  offset <- stats::setNames(cumsum(c(0L, horizons))[seq_along(ids)], ids)
  cols <- zuk_quantile_columns(fc)
  cols <- cols[offset[nd[[id]]] + step, , drop = FALSE]
  rownames(cols) <- NULL
  cols
}

# Place one series' requested index values on its future grid: the training
# index extended by its own spacing, exactly as forecast() extends it. Returns
# each value's step and the grid up to the furthest step asked for.
place_on_grid <- function(object, key, wanted, call = rlang::caller_env()) {
  observed <- object$indices[[key]]
  last <- observed[[length(observed)]]
  refuse <- function(message, requested) {
    zuk_abort_capability(
      message,
      model_id = object$model$model_id,
      revision = object$model$revision,
      capability = "future_index",
      requested = requested,
      supported = "future steps of the series' training index",
      call = call,
      .envir = parent.frame()
    )
  }
  # A first guess at the furthest step from the typical spacing, then doubled
  # while a requested value still lies beyond the grid. Calendar spacings are
  # not a fixed number of days, so the guess can fall a little short.
  spacing <- if (length(observed) >= 2L) {
    stats::median(diff(as.numeric(observed)))
  } else {
    1
  }
  reach <- suppressWarnings(
    (max(as.numeric(wanted), na.rm = TRUE) - as.numeric(last)) / spacing
  )
  size <- max(length(wanted), if (is.finite(reach)) ceiling(reach) else 0, 1)
  for (attempt in 1:4) {
    grid <- extend_index(observed, size, call = call)
    step <- match(wanted, grid)
    beyond <- is.na(step) & !is.na(wanted) &
      tryCatch(wanted > grid[[size]], error = function(e) FALSE)
    if (!any(beyond)) break
    size <- size * 2L
  }
  if (anyNA(step)) {
    early <- is.na(step) & !is.na(wanted) &
      tryCatch(wanted <= last, error = function(e) FALSE)
    if (any(early)) {
      refuse(
        c(
          "{.arg new_data} asks for index values at or before the end of training.",
          "x" = "Series {.val {key}} was fitted up to {.val {format(last)}}."
        ),
        format(wanted[early])
      )
    }
    refuse(
      c(
        "{.arg new_data} has index values that are not future steps of the series.",
        "x" = "Series {.val {key}}: {.val {format(wanted[is.na(step)])}}.",
        "i" = "Each value must lie on the training index's spacing after {.val {format(last)}}."
      ),
      format(wanted[is.na(step)])
    )
  }
  list(step = step, grid = grid[seq_len(max(step))])
}
