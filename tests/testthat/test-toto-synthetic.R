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

test_that("the pinned Toto state layout is the checkpoint's", {
  # Literal shapes from the checkpoint's safetensors header at revision
  # 8306a980, row-major [out, in]; the checkpoint tier compares every entry
  # with the header itself (test-parity-toto.R).
  spec <- toto_expected_state_spec(toto_synthetic_config())
  expect_length(spec, 48L)
  expect_identical(names(spec), names(toto_weight_map(toto_synthetic_config())))
  expect_identical(spec[["patch_proj.linear1.weight"]], c(1024L, 64L))
  expect_identical(spec[["transformer.layers.0.attn.in_proj.weight"]], c(768L, 256L))
  expect_identical(spec[["transformer.layers.3.ffn.fc1.weight"]], c(1376L, 256L))
  expect_identical(spec[["transformer.layers.3.ffn.fc2.weight"]], c(256L, 688L))
  expect_identical(spec[["transformer.layers.2.attn_tau"]], integer())
  expect_identical(
    spec[["output_head.param_projection.proj.linear2.weight"]], c(288L, 1024L)
  )
  expect_equal(sum(vapply(spec, prod, numeric(1))), 4144456)
  # The helper derives its shapes separately; the two must agree.
  expect_identical(spec, toto_synthetic_shapes())
})

test_that("a tensor of the wrong shape is refused before the store is built", {
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(config)
  name <- "patch_proj.linear1.weight"            # the array c(64, 1024)
  bad <- list(
    transposed = t(weights[[name]]),
    short_by_one_row = weights[[name]][-1L, , drop = FALSE],
    one_dimensional = as.numeric(weights[[name]])
  )
  for (case in names(bad)) {
    broken <- weights
    broken[[name]] <- bad[[case]]
    error <- expect_error(toto_constructor(config, broken),
                          class = "zuk_error_checkpoint", info = case)
    expect_identical(error$tensor, name, info = case)
    expect_identical(error$expected$shape, c(1024L, 64L), info = case)
  }
  # A scalar residual gain given as a vector, and a bias given as a matrix.
  broken <- weights
  broken[["transformer.layers.1.attn_tau"]] <- c(0.5, 0.5)
  error <- expect_error(toto_constructor(config, broken), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "transformer.layers.1.attn_tau")
  broken <- weights
  broken[["patch_proj.linear1.bias"]] <- matrix(weights[["patch_proj.linear1.bias"]], 32L)
  error <- expect_error(toto_constructor(config, broken), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "patch_proj.linear1.bias")
  # Integer storage, as zulm returns for an I32 tensor.
  broken <- weights
  broken[["transformer.layers.0.attn_tau"]] <- 1L
  error <- expect_error(toto_constructor(config, broken), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "transformer.layers.0.attn_tau")
})

test_that("a Toto handle keeps no reference to the double-precision weights", {
  # The store holds float32 copies; the doubles would triple the resident
  # footprint (#60).
  model <- toto_synthetic_model()
  expect_true(all(vapply(closure_bindings(model, "weights"), is.null, logical(1))))
})

test_that("every pinned Toto config field is refused when perturbed alone", {
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(config)
  for (perturbation in toto_config_perturbations()) {
    field <- perturbation[[1]]
    info <- paste(field, "=", deparse(perturbation[[2]]))
    variant <- config
    variant[[field]] <- perturbation[[2]]
    error <- expect_error(toto_constructor(variant, weights),
                          class = "zuk_error_checkpoint", info = info)
    expect_identical(error$tensor, "config.json", info = info)
  }
})

test_that("a config field left out takes its pinned value", {
  # The pinned values are the defaults, so the graph must read them rather
  # than the missing field (#71).
  config <- toto_synthetic_config()
  weights <- toto_synthetic_weights(config)
  series <- 100 + cumsum(rep(0.5, 160))
  levels <- c(0.1, 0.5, 0.9)
  expected <- toto_constructor(config, weights)$predict_fn(series, 16L, levels)
  sparse <- config[setdiff(names(config), c(
    "d_model", "d_ff", "num_heads", "num_layers", "qk_dim", "v_dim",
    "patch_size", "layer_group_size", "num_variate_layers_per_group",
    "norm_eps", "quantiles"
  ))]
  model <- toto_constructor(sparse, weights)
  expect_identical(model$config$norm_eps, 1e-4)
  expect_identical(model$predict_fn(series, 16L, levels), expected)
})
