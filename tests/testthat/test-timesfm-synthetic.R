# Structural invariants of the native TimesFM port, checked on a reduced-config
# network with synthetic weights.
#
# Numerical parity against the pinned reference needs the 925 MB checkpoint and
# stays opt-in. These invariants do not: they follow from the *structure* of the
# forward pass and the decode rather than from any particular weights, so they
# need no download. The port runs on zulm, so they run in the ordinary
# deterministic suite on every R CMD check leg, which makes them the part of the
# native port that every push actually exercises.

test_that("the store holds every checkpoint value once, split and scaled as the module", {
  config <- timesfm_synthetic_config()
  spec <- timesfm_expected_state_spec(config)
  weights <- timesfm_synthetic_weights(config)
  runtime <- timesfm_zulm_runtime(config, weights)

  expect_identical(length(spec), 34L)
  # The fused projection splits into three and the query scale is folded, so
  # the store holds as many values as the checkpoint, and states are not
  # parameters.
  expect_identical(zulm::zl_param_count(runtime$store), sum(vapply(spec, prod, numeric(1))))
  # The fused projection is q, then k, then v along its output dimension.
  qkv <- weights[["stacked_xf.1.attn.qkv_proj.weight"]]
  expect_equal(zulm::zl_param_get(runtime$store, "stacked_xf.1.attn.k"),
               zulm_f32(qkv[, 33:64]))
  expect_equal(zulm::zl_param_get(runtime$store, "stacked_xf.1.attn.v"),
               zulm_f32(qkv[, 65:96]))
  # The per-dimension query scale: softplus of the weight, over ln 2 sqrt(d).
  s <- as.numeric(weights[["stacked_xf.0.attn.per_dim_scale.per_dim_scale"]])
  expect_equal(as.numeric(zulm::zl_param_get(runtime$store, "stacked_xf.0.attn.pds")),
               zulm_f32(log1p(exp(s)) / log(2) / sqrt(8)), tolerance = 1e-7)
})

test_that("forecasts are antisymmetric under a sign flip", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- c(0.1, 0.5, 0.9)
  context <- as.numeric(sin(seq_len(40) / 3) * 5)

  # The decoder averages a forward and a flipped pass, so on a mixed-sign series
  # --- where the positivity clamp applies in neither direction --- this is exact,
  # not approximate, in one block and through the decode alike. It fails
  # immediately if timesfm_channel_layout() ever reverses the wrong channel range.
  for (h in c(4L, 20L)) {
    q <- timesfm_predict_batch(runtime, list(context), h, levels, config)[[1]]
    flipped <- timesfm_predict_batch(runtime, list(-context), h, levels, config)[[1]]
    expect_equal(flipped, -q[, rev(seq_along(levels)), drop = FALSE])
  }
})

test_that("the positivity clamp follows the sign of the observed context", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- c(0.1, 0.5, 0.9)

  positive <- as.numeric(50 + sin(seq_len(40) / 3) * 5)
  mixed <- as.numeric(-2 + sin(seq_len(40) / 3) * 5)

  from_positive <- timesfm_predict_batch(runtime, list(positive), 4L, levels, config)[[1]]
  from_mixed <- timesfm_predict_batch(runtime, list(mixed), 4L, levels, config)[[1]]

  # An all-positive history is clamped at zero; a series that dips below zero
  # must not be. Every committed parity fixture but two is strictly positive, so
  # this is the cheap standing check on the other branch.
  expect_true(all(from_positive >= 0))
  expect_true(any(from_mixed < 0))
})

test_that("the positivity clamp lifts every negative value to zero", {
  # A history around 50 forecasts above zero with or without the clamp, so the
  # flags are driven directly, with decodes that go negative.
  layout <- timesfm_channel_layout(timesfm_synthetic_config())
  steps <- 4L
  decode <- function(shift) {
    m <- matrix(seq(-3, 2, length.out = layout$outputs), steps, layout$outputs,
                byrow = TRUE) + shift
    list(point = m, quantiles = m)
  }
  forward <- decode(-1)
  flipped <- decode(0)

  unclamped <- timesfm_forecast_flags(forward, flipped, steps, FALSE, layout)
  clamped <- timesfm_forecast_flags(forward, flipped, steps, TRUE, layout)
  expect_true(any(unclamped < 0))
  expect_true(all(clamped >= 0))
  expect_identical(clamped, pmax(unclamped, 0))
})

test_that("repeated inference is bit-identical and silent", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  context <- as.numeric(10 + cumsum(sin(seq_len(40))))

  # The key-value cache outlives a call, so the decode is repeated too.
  for (h in c(6L, 20L)) {
    first <- expect_silent(
      timesfm_predict_batch(runtime, list(context), h, c(0.1, 0.5, 0.9), config)
    )
    second <- expect_silent(
      timesfm_predict_batch(runtime, list(context), h, c(0.1, 0.5, 0.9), config)
    )
    expect_identical(first, second)
  }
})

test_that("the batch path equals the loop path, through the decode too", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- c(0.1, 0.5, 0.9)
  # Padding differs between the batched and the looped calls, and the shorter
  # series of each pair carries whole patches of it, so this also proves the
  # mask keeps padded positions out of the result. The short pair decodes two
  # series to a cache block each, so a series' rows depend on its place in
  # the batch.
  pairs <- list(
    list(as.numeric(10 + sin(seq_len(40) / 2) * 3), as.numeric(-4 + cos(seq_len(24) / 5) * 2)),
    list(as.numeric(8 + sin(seq_len(8))), as.numeric(c(3, 5, 4)))
  )
  for (contexts in pairs) {
    for (h in c(6L, 20L)) {
      batched <- timesfm_predict_batch(runtime, contexts, c(h, h), levels, config)
      looped <- lapply(contexts, function(ctx) {
        timesfm_predict_batch(runtime, list(ctx), h, levels, config)[[1]]
      })
      # The contract says the batch path is an optimisation, never a different
      # model. Compared within the float32 budget rather than bit-exactly: the
      # batch dimension alone may change reduction shapes.
      for (i in seq_along(contexts)) {
        expect_close_f32(batched[[i]], looped[[i]])
      }
    }
  }
})

test_that("a series is unaffected by the horizons of its batch neighbours", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- c(0.1, 0.5, 0.9)
  # 50 observations fit the h = 4 budget (56) but not the h = 20 budget (40),
  # so a shared truncation would visibly shorten this series.
  long <- as.numeric(20 + sin(seq_len(50) / 4) * 6)
  short <- as.numeric(5 + cos(seq_len(16) / 3))

  alone <- timesfm_predict_batch(runtime, list(long), 4L, levels, config)[[1]]
  together <- timesfm_predict_batch(
    runtime, list(long, short), c(4L, 20L), levels, config
  )[[1]]
  # Within the float32 budget, not bit-exactly. Sharing the batch's longest
  # horizon would truncate this series from 50 observations to 40 and move the
  # forecast far beyond any rounding difference.
  expect_close_f32(together, alone)
})

test_that("the cached decode equals an uncached forward over the grown sequence", {
  config <- timesfm_synthetic_config()
  # Weights three times the default scale make the decoded blocks move by
  # whole units, so a cache row read from the wrong place shows. Larger still,
  # the autoregressive feedback amplifies float32 rounding past the budget.
  runtime <- timesfm_synthetic_runtime(config, sd = 0.15)
  # horizon_length is 8, so 20 is one block from the context and two decoded
  # through the cache. The second series has a whole patch of padding.
  prepared <- timesfm_prepare_batch(
    list(as.numeric(30 + sin(seq_len(36) / 3) * 4), as.numeric(c(2, -1, 4, 3, 0, 5, 1))),
    c(20L, 20L), config
  )
  cached <- timesfm_zulm_decode(runtime, prepared$inputs, prepared$masks, 20L, config)
  # The oracle re-encodes the context and every decoded patch at each step,
  # reading no cache: the reference's attention over the same sequence.
  uncached <- timesfm_zulm_decode(runtime, prepared$inputs, prepared$masks, 20L, config,
                                  cache = FALSE)
  for (i in 1:2) {
    expect_identical(dim(cached$point[[i]]), c(24L, 10L))
    expect_close_f32(cached$point[[i]], uncached$point[[i]])
    expect_close_f32(cached$quantiles[[i]], uncached$quantiles[[i]])
  }
  # The decode steps move the forecast: the cache is read, not bypassed.
  expect_gt(stats::sd(cached$point[[1]][17:24, 6]), 0)
})

test_that("nothing a previous call left in the cache reaches a forecast", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- c(0.1, 0.5, 0.9)
  context <- as.numeric(30 + sin(seq_len(40) / 3) * 4)

  # A single block needs no cache, so none is held.
  timesfm_predict_batch(runtime, list(context), 8L, levels, config)
  expect_false(runtime$has_cache)
  first <- timesfm_predict_batch(runtime, list(context), 20L, levels, config)
  expect_true(runtime$has_cache)

  # Every row a call reads is written by that call first, so poisoning the
  # whole cache between calls changes nothing. A masked stale row would still
  # be read, at weight zero, and 0 * NaN is NaN.
  for (idx in 0:1) {
    for (kind in c("kcache", "vcache")) {
      name <- sprintf("stacked_xf.%d.attn.%s", idx, kind)
      zulm::zl_state_set(runtime$store, name,
                         array(NaN, dim(zulm::zl_state_get(runtime$store, name))))
    }
  }
  expect_identical(timesfm_predict_batch(runtime, list(context), 20L, levels, config), first)
})

test_that("multi-block horizons decode autoregressively and stay well formed", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  levels <- seq(0.1, 0.9, by = 0.1)
  context <- as.numeric(30 + sin(seq_len(40) / 3) * 4)

  # horizon_length is 8, so 20 spans three output blocks and exercises the
  # cached decode loop rather than a single forward pass.
  q <- timesfm_predict_batch(runtime, list(context), 20L, levels, config)[[1]]

  expect_identical(dim(q), c(20L, 9L))
  expect_true(all(is.finite(q)))
  expect_true(all(apply(q, 1L, function(row) all(diff(row) >= 0))))
})

test_that("the handle refuses a horizon past the quantile head", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  context <- as.numeric(12 + sin(seq_len(16) / 3))

  # quantile_horizon_length is 32: 32 is the longest horizon, and 33 is a
  # typed refusal rather than an out-of-bounds subscript in the flags.
  q <- timesfm_predict_batch(runtime, list(context), 32L, c(0.1, 0.9), config)[[1]]
  expect_identical(dim(q), c(32L, 2L))
  error <- expect_error(
    timesfm_predict_batch(runtime, list(context, context), c(4L, 33L), c(0.1, 0.9), config),
    class = "zuk_error_capability"
  )
  expect_identical(error$requested, 33L)
  expect_identical(error$supported, 32L)
})

test_that("all nine trained levels resolve, and an untrained one is refused", {
  config <- timesfm_synthetic_config()
  runtime <- timesfm_synthetic_runtime(config)
  context <- as.numeric(12 + sin(seq_len(40) / 3))

  # Spelled the way the catalogue advertises them; seq() and the literals a
  # config parses differ at 0.3 and 0.7.
  q <- timesfm_predict_batch(
    runtime, list(context), 4L, seq(0.1, 0.9, by = 0.1), config
  )[[1]]
  expect_identical(dim(q), c(4L, 9L))
  expect_true(all(is.finite(q)))

  error <- expect_error(
    timesfm_predict_batch(runtime, list(context), 4L, c(0.05, 0.5), config),
    class = "zuk_error_quantile_levels"
  )
  expect_s3_class(error, "zuk_error_recoverable")
})

test_that("context truncation keeps exactly the usable history, either side of it", {
  model <- timesfm_synthetic_model()
  levels <- c(0.1, 0.5, 0.9)
  # Distinct early values, so keeping or dropping one oldest point shows.
  series <- function(n) {
    x <- as.numeric(20 + sin(seq_len(n) / 3) * 4)
    x[1:3] <- c(60, -30, 45)
    x
  }
  direct <- function(x, h) model$predict_fn(x, h, levels)
  engine <- function(x, h) zuk_run_batches(model, list(x), h, levels)[[1]]
  differs <- function(a, b) expect_false(isTRUE(all.equal(a, b)))

  # max_context is 56, which is also the usable history at h = 8. At h = 9
  # the horizon crosses into a second output block and leaves 48.
  expect_identical(model$capabilities$max_context, 56L)
  for (h in c(4L, 8L, 9L)) {
    limit <- timesfm_usable_context(h, timesfm_synthetic_config())
    expect_identical(limit, if (h == 9L) 48L else 56L)
    for (n in limit + -1:1) {
      x <- series(n)
      kept <- utils::tail(x, min(n, limit))
      expected <- direct(kept, h)
      expect_equal(engine(x, h), expected)
      expect_equal(direct(x, h), expected)
      # The oracle can tell one point apart: nothing more was dropped.
      differs(expected, direct(utils::tail(kept, length(kept) - 1L), h))
    }
  }
})
