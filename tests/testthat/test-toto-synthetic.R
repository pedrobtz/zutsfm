# Structural invariants of the native Toto port, on synthetic weights so they
# run without the checkpoint. Numerical parity against the pinned reference is
# a separate gate; see test-parity-toto.R.

test_that("the synthetic weights cover the weight map exactly", {
  config <- toto_synthetic_config()
  map <- toto_weight_map(config)
  weights <- toto_synthetic_weights(config)

  expect_length(map, 48L)
  expect_identical(names(weights), names(map))
  expect_identical(anyDuplicated(unname(map)), 0L)
  # What the store holds is named by the map, so nothing is left unset.
  store <- toto_zulm_store(weights, config)
  expect_length(store$taus, as.integer(config$num_layers))
})

test_that("the constructor yields a conforming architecture", {
  model <- toto_synthetic_model()

  expect_s3_class(model, "zuk_model")
  expect_identical(model$architecture, "toto2")
  expect_identical(model$capabilities$max_context, 4096L)
  expect_equal(model$capabilities$quantile_levels, seq(0.1, 0.9, by = 0.1))
  expect_false(model$capabilities$multivariate)
  expect_identical(model$capabilities$license, "Apache-2.0")
})

test_that("Toto passes the architecture contract", {
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(config)

  report <- zuk_check_architecture(
    function(cfg, w) toto_constructor(config, weights),
    weights = weights,
    context = 100 + 0.5 * seq_len(320) + 10 * sin(seq_len(320) * 2 * pi / 24),
    h = 24L,
    quantile_levels = c(0.1, 0.5, 0.9),
    error = FALSE
  )
  expect_false(any(!is.na(report$ok) & !report$ok))
})

test_that("a forecast does not depend on which series share its batch", {
  model <- toto_synthetic_model()
  levels <- seq(0.1, 0.9, by = 0.1)
  long <- 100 + 0.5 * seq_len(200) + 10 * sin(seq_len(200) * 2 * pi / 24)
  short <- 50 - 0.2 * seq_len(73) + 4 * cos(seq_len(73) * 2 * pi / 12)

  # Unequal lengths are the point: the shorter series is left-padded to the
  # batch width, creating fully unobserved leading patches that must be
  # excluded from attention. Without that exclusion this forecast moves.
  batched <- model$predict_batch_fn(list(long, short), c(12L, 12L), levels,
                                    device = "cpu")
  alone <- lapply(list(long, short), function(series) {
    model$predict_fn(series, 12L, levels)
  })
  for (i in seq_along(alone)) {
    expect_equal(batched[[i]], alone[[i]], tolerance = 1e-5)
  }
})

test_that("inference is deterministic, quiet, and monotone", {
  model <- toto_synthetic_model()
  levels <- seq(0.1, 0.9, by = 0.1)
  series <- 100 + cumsum(rep(0.5, 160))

  expect_silent(first <- model$predict_fn(series, 16L, levels))
  second <- model$predict_fn(series, 16L, levels)
  expect_identical(first, second)

  expect_identical(dim(first), c(16L, 9L))
  expect_true(all(is.finite(first)))
  expect_true(all(apply(first, 1L, function(row) all(diff(row) >= 0))))
})

test_that("unsupported requests are refused before any tensor work", {
  model <- toto_synthetic_model()

  expect_error(
    zuk_run_batches(model, list(rnorm(100)), 12L, c(0.15, 0.5)),
    class = "zuk_error_quantile_levels"
  )
  expect_error(
    zuk_run_batches(model, list(rnorm(100)), 5000L, c(0.1, 0.5, 0.9)),
    class = "zuk_error_capability"
  )
})

test_that("the horizon limit is 768, either side of it", {
  model <- toto_synthetic_model()
  levels <- c(0.1, 0.5, 0.9)
  context <- 100 + 0.5 * seq_len(64)

  for (h in c(767L, 768L)) {
    out <- zuk_run_batches(model, list(context), h, levels)
    expect_identical(dim(out[[1]]), c(h, 3L))
  }
  error <- expect_error(
    zuk_run_batches(model, list(context), 769L, levels),
    class = "zuk_error_capability"
  )
  expect_identical(error$capability, "horizon")
  expect_identical(error$supported, 768)
})

test_that("context truncation keeps exactly the last 4096 points, either side of it", {
  model <- toto_synthetic_model()
  levels <- c(0.1, 0.5, 0.9)
  limit <- model$capabilities$max_context
  expect_identical(limit, 4096L)
  # Distinct early values, so keeping or dropping one oldest point moves the
  # causal scaler, and with it the forecast.
  series <- function(n) {
    x <- 100 + sin(seq_len(n) / 7)
    x[1:3] <- c(5000, -3000, 4000)
    x
  }
  differs <- function(a, b) expect_false(isTRUE(all.equal(a, b)))

  for (n in limit + -1:1) {
    x <- series(n)
    kept <- utils::tail(x, min(n, limit))
    expected <- model$predict_fn(kept, 4L, levels)
    # Through the engine, and straight into the handle, which truncates too.
    expect_equal(zuk_run_batches(model, list(x), 4L, levels)[[1]], expected)
    expect_equal(model$predict_fn(x, 4L, levels), expected)
    differs(expected, model$predict_fn(utils::tail(kept, length(kept) - 1L), 4L, levels))
  }
})

test_that("an incompatible checkpoint variant is rejected", {
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(config)

  wrong_ratio <- config
  wrong_ratio$residual_attn_ratio <- 4.0
  expect_error(toto_constructor(wrong_ratio, weights),
               class = "zuk_error_checkpoint")

  wrong_flag <- config
  wrong_flag$use_xpos <- FALSE
  expect_error(toto_constructor(wrong_flag, weights),
               class = "zuk_error_checkpoint")

  expect_error(toto_constructor(config, NULL), class = "zuk_error_checkpoint")
})

test_that("zulm computes what the torch module computed, on any weights", {
  # The torch module passed parity against every official fixture before
  # the port moved to zulm. Stage 11 deleted it, after freezing what it
  # computed on these synthetic weights (.agents/generate-toto-synthetic-
  # reference.R), so the zulm graph keeps an oracle independent of itself
  # for weights no official fixture covers, on every leg and with no
  # checkpoint. Unit variance, as u-muP trains them: at the helper's default
  # of 0.05 the network barely moves the forecast, and a 1% change to one
  # weight tensor stays inside the budget; at 1 it fails by several budgets.
  fixture <- read_toto_synthetic_fixture("cross_runtime")
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(
    config, seed = fixture$reference$weights$seed, sd = fixture$reference$weights$sd
  )
  model <- toto_constructor(config, weights)

  long <- 100 + 0.5 * seq_len(200) + 10 * sin(seq_len(200) * 2 * pi / 24)
  short <- 50 - 0.2 * seq_len(73) + 4 * cos(seq_len(73) * 2 * pi / 12)
  contexts <- list(long = long, short = short, "-long" = -long)[unlist(fixture$contexts)]
  horizons <- as.integer(unlist(fixture$horizons))
  levels <- as.numeric(unlist(fixture$quantile_levels))
  actual <- model$predict_batch_fn(unname(contexts), horizons, levels, device = "cpu")
  for (i in seq_along(contexts)) {
    expected <- do.call(rbind, lapply(fixture$expected_quantiles[[i]], unlist))
    expect_identical(dim(actual[[i]]), dim(expected))
    expect_close_f32(actual[[i]], expected, atol = fixture$atol, rtol = fixture$rtol)
  }
})

test_that("a handle restored from a saved session is a classed, recoverable error", {
  model <- toto_synthetic_model()
  path <- withr::local_tempfile(fileext = ".rds")
  saveRDS(model, path)
  restored <- readRDS(path)

  # zulm's store does not survive serialisation; the engine says what to do
  # rather than passing on zulm's own condition.
  error <- expect_error(
    zuk_run_batches(restored, list(as.numeric(1:64)), 4L, c(0.1, 0.5, 0.9)),
    class = "zuk_error_capability"
  )
  expect_s3_class(error, "zuk_error_recoverable")
  expect_identical(error$capability, "model_handle")
  expect_identical(error$model_id, "synthetic/toto")
  expect_error(
    forecast(restored, data.frame(t = 1:64, y = as.numeric(1:64)), h = 4,
             index = "t", target = "y"),
    class = "zuk_error_capability"
  )
})

test_that("a context shorter than one patch is refused, not padded with zeros", {
  model <- toto_synthetic_model()
  levels <- c(0.1, 0.5, 0.9)
  long <- 100 + 0.5 * seq_len(200)

  # The final context patch is read as observed, as upstream does, so a
  # shorter series would have zeros read as data: a constant 42 of length 1
  # once forecast a median of 18. Refused alone, beside a long series, and
  # through the engine, either side of the 32-point patch.
  for (n in c(1L, 16L, 31L)) {
    error <- expect_error(model$predict_fn(rep(42, n), 4L, levels),
                          class = "zuk_error_context_length")
    expect_s3_class(error, "zuk_error_recoverable")
    expect_identical(error$requested, n)
    expect_error(
      model$predict_batch_fn(list(long, rep(42, n)), c(4L, 4L), levels, device = "cpu"),
      class = "zuk_error_context_length"
    )
    expect_error(zuk_run_batches(model, list(rep(42, n)), 4L, levels),
                 class = "zuk_error_context_length")
  }
  # One whole patch is enough, and a constant forecasts the constant.
  q <- model$predict_fn(rep(42, 32L), 4L, levels)
  expect_equal(q, matrix(42, 4L, 3L), tolerance = 1e-5)
})
