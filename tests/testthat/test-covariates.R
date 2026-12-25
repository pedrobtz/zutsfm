# The caller-facing covariate surface: plain R and the tidyverts route.

test_that("covariates must be named, not inferred from leftover columns", {
  # panel_spec() already derives an unspecified target as the first measured
  # variable, so treating extra columns as covariates would silently change
  # which column is forecast. Extra columns are therefore ignored by default.
  seen <- NULL
  local_grouped_stub(function(x) seen <<- x)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)

  forecast(model, sales_panel(), h = 3, index = "day", key = "store",
           target = "sales")
  expect_true(all(seen$groups$target))
  expect_length(seen$contexts, 2L)
})

test_that("a covariate is future-known when future values are supplied", {
  seen <- NULL
  local_grouped_stub(function(x) seen <<- x)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)

  future <- data.frame(store = rep(c("a", "b"), each = 3), day = rep(31:33, 2),
                       promo = c(1, 0, 1, 0, 1, 0))
  fc <- forecast(model, sales_panel(), h = 3, index = "day", key = "store",
                 target = "sales", covariates = c("promo", "traffic"),
                 future = future)

  # Each task is one target followed by its two covariate rows.
  expect_identical(seen$groups$target, c(TRUE, FALSE, FALSE, TRUE, FALSE, FALSE))
  expect_identical(length(unique(seen$groups$id)), 2L)
  # promo appears in `future`, traffic does not, so their kinds are inferred.
  expect_equal(seen$groups$future[[2]], c(1, 0, 1))
  expect_null(seen$groups$future[[3]])
  expect_identical(nrow(fc), 6L)
})

test_that("cross-series learning is opt-in", {
  tasks <- NULL
  # Several series in one task means several targets in it, which is what the
  # multivariate flag governs -- cross-learning across items and multivariate
  # forecasting are the same channel.
  local_grouped_stub(
    function(x) tasks <<- c(tasks, length(unique(x$groups$id))),
    caps = grouped_capabilities(multivariate = TRUE, past_covariates = TRUE,
                                future_covariates = TRUE)
  )
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  panel <- sales_panel()

  forecast(model, panel, h = 3, index = "day", key = "store", target = "sales")
  expect_identical(tasks, 2L)

  tasks <- NULL
  forecast(model, panel, h = 3, index = "day", key = "store", target = "sales",
           group = "region")
  expect_identical(tasks, 1L)
})

test_that("grouping series together needs a multivariate checkpoint", {
  local_grouped_stub(function(x) NULL,
                     caps = grouped_capabilities(past_covariates = TRUE))
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  expect_error(
    forecast(model, sales_panel(), h = 3, index = "day", key = "store",
             target = "sales", group = "region"),
    class = "zuk_error_capability"
  )
})

test_that("malformed covariate requests are refused", {
  local_grouped_stub(function(x) NULL)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  panel <- sales_panel()
  ask <- function(...) {
    forecast(model, panel, h = 3, index = "day", key = "store",
             target = "sales", ...)
  }
  future <- data.frame(store = rep(c("a", "b"), each = 3), day = rep(31:33, 2),
                       promo = c(1, 0, 1, 0, 1, 0))

  expect_error(ask(covariates = "absent"), class = "zuk_error_capability")
  expect_error(ask(covariates = "sales"), class = "zuk_error_capability")
  expect_error(ask(covariates = "promo", future = future[1:4, ]),
               class = "zuk_error_capability")
  expect_error(ask(covariates = "promo", future = as.list(future)),
               class = "zuk_error_capability")
  expect_error(ask(group = "promo"), class = "zuk_error_capability")
  expect_error(ask(group = "absent"), class = "zuk_error_capability")
})

test_that("future values are matched to the forecast's index, not row order", {
  seen <- NULL
  local_grouped_stub(function(x) seen <<- x)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  ask <- function(future) {
    forecast(model, sales_panel(), h = 3, index = "day", key = "store",
             target = "sales", covariates = "promo", future = future)
    seen$groups$future[c(2, 4)]
  }
  future <- data.frame(store = rep(c("a", "b"), each = 3), day = rep(31:33, 2),
                       promo = c(1, 2, 3, 4, 5, 6))
  sorted <- ask(future)
  expect_equal(sorted, list(c(1, 2, 3), c(4, 5, 6)))

  # Reversing the rows used to reverse the covariate path the model saw.
  expect_equal(ask(future[nrow(future):1, ]), sorted)

  # An index that is not the forecast's own used to be accepted unchanged.
  shifted <- future
  shifted$day <- shifted$day + 100L
  expect_error(ask(shifted), class = "zuk_error_capability")
  repeated <- future
  repeated$day[2] <- 31L
  expect_error(ask(repeated), class = "zuk_error_capability")
})

test_that("a future frame without the index column is used in row order", {
  # The documented shape names only the key and the covariates, so a frame
  # without the index keeps working, in the order given.
  seen <- NULL
  local_grouped_stub(function(x) seen <<- x)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  future <- data.frame(store = rep(c("a", "b"), each = 3), promo = c(3, 2, 1, 6, 5, 4))
  forecast(model, sales_panel(), h = 3, index = "day", key = "store",
           target = "sales", covariates = "promo", future = future)
  expect_equal(seen$groups$future[c(2, 4)], list(c(3, 2, 1), c(6, 5, 4)))
})

test_that("covariates must be finite numbers, past and future", {
  local_grouped_stub(function(x) NULL)
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  ask <- function(panel = sales_panel(), future = NULL, covariates = "promo") {
    forecast(model, panel, h = 3, index = "day", key = "store",
             target = "sales", covariates = covariates, future = future)
  }
  future <- data.frame(store = rep(c("a", "b"), each = 3), day = rep(31:33, 2),
                       promo = c(1, 0, 1, 0, 1, 0))

  # A missing future value used to end in an internal contract error.
  missing_ahead <- future
  missing_ahead$promo[3] <- NA
  expect_error(ask(future = missing_ahead), class = "zuk_error_capability")
  infinite_ahead <- future
  infinite_ahead$promo[3] <- Inf
  expect_error(ask(future = infinite_ahead), class = "zuk_error_capability")

  missing_past <- sales_panel()
  missing_past$traffic[5] <- NA
  expect_error(ask(missing_past, covariates = "traffic"),
               class = "zuk_error_capability")

  # A factor used to reach the model as its level codes.
  factor_past <- sales_panel()
  factor_past$promo <- factor(factor_past$promo, levels = c(1, 0))
  expect_error(ask(factor_past), class = "zuk_error_capability")
  character_past <- sales_panel()
  character_past$promo <- as.character(character_past$promo)
  expect_error(ask(character_past), class = "zuk_error_capability")
  factor_ahead <- future
  factor_ahead$promo <- factor(factor_ahead$promo, levels = c(1, 0))
  expect_error(ask(future = factor_ahead), class = "zuk_error_capability")

  expect_s3_class(ask(future = future), "zuk_forecast")
})

test_that("TSFM() regressors must be finite numbers", {
  skip_if_not_installed("fabletools")
  skip_if_not_installed("tsibble")
  local_grouped_stub(function(x) NULL)
  on.exit(zuk_unload(), add = TRUE)
  history <- tsibble::tsibble(
    day = 1:30, sales = as.numeric(cumsum(rep(2, 30))),
    promo = rep(c(0, 1), 15), index = day
  )
  # `.safely = FALSE` lets a training error through, where fabletools would
  # otherwise turn it into a warning and a null model.
  fit <- function(data) {
    fabletools::model(data, m = TSFM(sales ~ xreg(promo), model_id = "stub"),
                      .safely = FALSE)
  }

  factor_history <- history
  factor_history$promo <- factor(factor_history$promo, levels = c(1, 0))
  expect_error(fit(factor_history), class = "zuk_error_capability")
  missing_history <- history
  missing_history$promo[4] <- NA
  expect_error(fit(missing_history), class = "zuk_error_capability")

  ahead <- tsibble::tsibble(day = 31:33, promo = c(1, NA, 0), index = day)
  expect_error(fabletools::forecast(fit(history), new_data = ahead),
               class = "zuk_error_capability")
})

test_that("a contract 1.0 checkpoint refuses covariates and groups as a capability", {
  # Recoverable, not internal: the consumer should pick another model, not
  # report a bug. Checked on the stub and on a native contract-1.0 model.
  ask <- function(model, ...) {
    error <- expect_error(
      forecast(model, sales_panel(), h = 3, index = "day", key = "store",
               target = "sales", ...),
      class = "zuk_error_capability"
    )
    expect_s3_class(error, "zuk_error_recoverable")
  }
  stub <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  toto <- toto_synthetic_model()
  for (model in list(stub, toto)) {
    ask(model, covariates = "promo")
    ask(model, group = "region")
  }
})

test_that("TSFM() carries regressors through the tidyverts specials", {
  skip_if_not_installed("fabletools")
  skip_if_not_installed("tsibble")
  seen <- NULL
  local_grouped_stub(function(x) seen <<- x)
  on.exit(zuk_unload(), add = TRUE)

  history <- tsibble::tsibble(
    day = 1:30, sales = as.numeric(cumsum(rep(2, 30))),
    promo = rep(c(0, 1), 15), traffic = as.numeric(1:30), index = day
  )
  ahead <- tsibble::tsibble(day = 31:33, promo = c(9, 8, 7), index = day)

  fits <- fabletools::model(
    history, m = TSFM(sales ~ xreg(promo) + past_xreg(traffic), model_id = "stub")
  )
  fc <- fabletools::forecast(fits, new_data = ahead)

  expect_identical(seen$groups$target, c(TRUE, FALSE, FALSE))
  # fabletools re-evaluates specials against new_data, so xreg() arrives as the
  # future values while past_xreg() correctly has none.
  expect_equal(seen$groups$future[[2]], c(9, 8, 7))
  expect_null(seen$groups$future[[3]])
  expect_identical(nrow(fc), 3L)
})

test_that("regressors are refused by a checkpoint that cannot use them", {
  skip_if_not_installed("fabletools")
  skip_if_not_installed("tsibble")
  history <- tsibble::tsibble(day = 1:30, sales = as.numeric(1:30),
                              promo = rep(c(0, 1), 15), index = day)
  # The built-in stub is contract 1.0 and declares no covariate channel.
  expect_warning(
    fits <- fabletools::model(history, m = TSFM(sales ~ xreg(promo),
                                                model_id = "stub")),
    "future-known"
  )
  zuk_unload("stub")
})
