test_that("batching loops predict_fn, aligned to inputs, when no batch fn", {
  set.seed(1)
  model <- zuk_pretrained("stub")
  contexts <- list(a = cumsum(rnorm(30)) + 100, b = cumsum(rnorm(40)) + 50)
  res <- zuk_run_batches(model, contexts, c(3, 5), c(0.1, 0.5, 0.9))

  expect_length(res, 2)
  expect_equal(dim(res[[1]]), c(3L, 3L))
  expect_equal(dim(res[[2]]), c(5L, 3L))
  expect_equal(res[[1]][, 2], rep(contexts$a[30], 3))  # median == last value
  expect_equal(res[[2]][, 2], rep(contexts$b[40], 5))
})

test_that("batching keeps exactly the last max_context points, either side of it", {
  seen <- NULL
  model <- recording_model(function(x) seen <<- x, max_context = 10L)
  # Straddle the limit: one short of it, at it, and one past it. Distinct
  # values, so a context that lost or kept one point too many shows.
  for (n in 9:11) {
    x <- as.numeric(seq_len(n)) * 3
    zuk_run_batches(model, list(x), 2L, c(0.1, 0.5, 0.9))
    expect_identical(seen[[1]], utils::tail(x, min(n, 10L)))
  }
})

test_that("missing values are omitted before the forward pass, but not at the end", {
  seen <- NULL
  model <- recording_model(function(x) seen <<- x)

  zuk_run_batches(model, list(c(1, NA, 3), c(NA, NA, 5, 6)), c(2L, 2L), 0.5)
  expect_identical(seen, list(c(1, 3), c(5, 6)))

  # A trailing NA is refused: every route dates a forecast from the last index
  # row, so forecasting from the last observation would misdate it.
  seen <- NULL
  error <- expect_error(
    zuk_run_batches(model, list(ok = c(1, 2, 3), late = c(1, 2, NA)), c(2L, 2L), 0.5),
    class = "zuk_error_capability"
  )
  expect_identical(error$capability, "context")
  expect_s3_class(error, "zuk_error_recoverable")
  expect_null(seen)
})

test_that("contexts that are not finite numeric vectors are refused", {
  seen <- NULL
  model <- recording_model(function(x) seen <<- x)
  refuse <- function(context) {
    error <- expect_error(
      zuk_run_batches(model, list(context), 2L, 0.5),
      class = "zuk_error_capability"
    )
    expect_identical(error$capability, "context")
  }

  refuse(c(1, Inf))
  refuse(c(-Inf, 1))
  refuse(matrix(1:4, 2))
  refuse("a")
  # Finite in double precision but not in float32, where every model computes.
  refuse(c(1, 1e40))
  refuse(c(-3.5e38, 1))
  expect_null(seen)

  zuk_run_batches(model, list(c(1, 3e38)), 2L, 0.5)
  expect_identical(seen, list(c(1, 3e38)))
})

test_that("a trailing NA is refused on the data-frame route too", {
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  values <- as.numeric(AirPassengers)

  error <- expect_error(
    forecast(model, data.frame(t = 1:146, y = c(values, NA, NA)), h = 3,
             index = "t", target = "y"),
    class = "zuk_error_capability"
  )
  expect_identical(error$capability, "context")

  # A leading NA is still omitted, and the forecast is dated from the last row.
  lead <- forecast(model, data.frame(t = 1:145, y = c(NA, values)), h = 3,
                   index = "t", target = "y")
  plain <- forecast(model, data.frame(t = 2:145, y = values), h = 3,
                    index = "t", target = "y")
  expect_identical(as.data.frame(lead), as.data.frame(plain))
  expect_identical(as.data.frame(lead)$t, 146:148)
})

test_that("an architecture's output is checked at the engine boundary", {
  levels <- c(0.1, 0.5, 0.9)
  contract_of <- function(answer, n = 1L) {
    model <- recording_model(function(x) NULL, answer = answer)
    error <- expect_error(
      zuk_run_batches(model, rep(list(c(1, 2, 3)), n), rep(2L, n), levels),
      class = "zuk_error_contract"
    )
    error$contract
  }
  good <- function(h) matrix(rep(c(1, 2, 3), each = h), h)

  with_na <- function(contexts, horizons, quantile_levels) {
    m <- good(horizons[[1]])
    m[2, 2] <- NA
    list(m)
  }
  crossing <- function(contexts, horizons, quantile_levels) {
    m <- good(horizons[[1]])
    m[1, ] <- c(1, 3, 2)
    list(m)
  }
  short <- function(contexts, horizons, quantile_levels) {
    list(good(horizons[[1]]))
  }

  expect_identical(contract_of(with_na), "finite forecasts")
  expect_identical(contract_of(crossing), "monotone quantiles")
  expect_identical(contract_of(short, n = 2L), "predict_batch return length")
})

test_that("a vectorised predict_batch_fn is chunked by batch_size", {
  set.seed(2)
  base <- zuk_pretrained("stub")
  seen <- integer(0)
  batch <- function(contexts, horizons, quantile_levels, device) {
    seen <<- c(seen, length(contexts))
    lapply(seq_along(contexts), function(i) {
      base$predict_fn(contexts[[i]], horizons[[i]], quantile_levels)
    })
  }
  base$predict_batch_fn <- batch

  contexts <- stats::setNames(lapply(1:5, function(i) rnorm(20)), letters[1:5])
  res <- zuk_run_batches(base, contexts, rep(2, 5), c(0.25, 0.75), batch_size = 2)
  expect_length(res, 5)
  expect_equal(seen, c(2L, 2L, 1L))  # 5 series in batches of 2
})

test_that("engine-boundary request validation happens before inference", {
  model <- zuk_pretrained("stub")
  model$predict_fn <- function(...) stop("inference was reached")

  expect_error(
    zuk_run_batches(model, list(1:3), 0, 0.5),
    class = "zuk_error_capability"
  )
  expect_error(
    zuk_run_batches(model, list(1:3), 1.5, 0.5),
    class = "zuk_error_capability"
  )
  expect_error(
    zuk_run_batches(model, list(1:3), 1, 0),
    class = "zuk_error_quantile_levels"
  )
  expect_error(
    zuk_run_batches(model, list(numeric()), 1, 0.5),
    class = "zuk_error_capability"
  )
  expect_error(
    zuk_run_batches(model, list(1:3), 1, 0.5, batch_size = 0),
    class = "zuk_error_capability"
  )
})

test_that("architecture return matrices are validated at the engine boundary", {
  base <- zuk_pretrained("stub")
  base$predict_fn <- function(context, h, quantile_levels) {
    matrix(0, nrow = h + 1L, ncol = length(quantile_levels))
  }
  error <- expect_error(
    zuk_run_batches(base, list(1:3), 2, c(0.1, 0.5)),
    class = "zuk_error_contract"
  )
  expect_identical(error$contract, "predict return shape")
  expect_identical(error$expected, c(2L, 2L))
})

test_that("unsupported trained quantiles fail before a TimesFM forward pass", {
  config <- timesfm_test_config()
  model <- new_zuk_model(
    architecture = "timesfm",
    config = config,
    capabilities = timesfm_capabilities(config),
    predict_fn = function(...) stop("inference was reached")
  )
  error <- expect_error(
    zuk_run_batches(model, list(1:32), 2, c(0.05, 0.5)),
    class = "zuk_error_quantile_levels"
  )
  expect_equal(error$requested, c(0.05, 0.5))
  expect_equal(error$supported, seq(0.1, 0.9, by = 0.1))
})

test_that("architectures receive the checkpoint's own quantile levels", {
  # The catalogue advertises seq(0.1, 0.9, by = 0.1) while config.json parses
  # literals; they differ at 0.3 and 0.7. Reading the levels off the catalogue
  # and forecasting with them is the documented consumer path, so the engine
  # must hand the architecture values it can select channels with by position.
  literal <- jsonlite::fromJSON("[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]")
  seen <- NULL
  model <- new_zuk_model(
    architecture = "recorder",
    config = list(),
    capabilities = new_zuk_capabilities(
      "recorder", max_context = 128L, quantile_levels = literal
    ),
    predict_fn = function(context, h, quantile_levels) {
      seen <<- quantile_levels
      matrix(rep(stats::qnorm(quantile_levels), each = h), nrow = h)
    }
  )

  advertised <- zuk_models(state = NULL)$quantile_levels[[1]]
  out <- zuk_run_batches(model, list(1:32), 2L, advertised)
  expect_identical(seen, literal)
  expect_true(all(is.finite(out[[1]])))
  expect_identical(dim(out[[1]]), c(2L, 9L))
})

test_that("interrupts between batches propagate without a partial result", {
  model <- zuk_pretrained("stub")
  completed <- 0L
  model$predict_batch_fn <- function(contexts, horizons, quantile_levels, device) {
    completed <<- completed + length(contexts)
    lapply(seq_along(contexts), function(i) {
      model$predict_fn(contexts[[i]], horizons[[i]], quantile_levels)
    })
  }
  checks <- 0L
  old <- options(zuk.interrupt_check = function() {
    checks <<- checks + 1L
    if (checks == 2L) {
      stop(structure(
        list(message = "simulated user interrupt", call = NULL),
        class = c("interrupt", "error", "condition")
      ))
    }
  })
  on.exit(options(old), add = TRUE)
  result <- NULL
  expect_condition(
    result <- zuk_run_batches(
      model, rep(list(1:8), 3L), rep(2L, 3L), c(0.1, 0.5, 0.9),
      batch_size = 1L
    ),
    class = "interrupt"
  )
  expect_identical(completed, 1L)
  expect_null(result)
})
