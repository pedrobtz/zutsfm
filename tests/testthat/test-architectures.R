test_that("all built-in architectures are registered", {
  expect_setequal(
    zuk_registry_archs(),
    c("stub", "ttm", "timesfm", "toto2", "chronos2")
  )
})

test_that("Chronos-2 is a curated checkpoint rather than a special case", {
  # It was rejected by id before the native port existed. Now it resolves like
  # any other catalogue entry, and it is the only supported checkpoint that
  # declares the grouped-input channels.
  entry <- zuk_models()[zuk_models()$model_id == "amazon/chronos-2", ]
  expect_identical(nrow(entry), 1L)
  expect_identical(entry$architecture, "chronos2")
  expect_true(entry$multivariate)
  expect_true(entry$past_covariates)
  expect_true(entry$future_covariates)
  expect_length(entry$quantile_levels[[1]], 21L)
  expect_true(zuk_registry_has("chronos2"))
})

test_that("chronos-2-small is a second pinned row of the same architecture", {
  entry <- zuk_models()[zuk_models()$model_id == "autogluon/chronos-2-small", ]
  expect_identical(nrow(entry), 1L)
  expect_identical(entry$architecture, "chronos2")
  expect_identical(entry$revision, "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a")
  expect_identical(entry$license, "Apache-2.0")
  expect_identical(entry$max_context, 8192L)
  expect_true(entry$multivariate)
  expect_true(entry$past_covariates)
  expect_true(entry$future_covariates)
  # A 13-level head that still holds the levels the consumer asks for.
  levels <- entry$quantile_levels[[1]]
  expect_length(levels, 13L)
  expect_true(all(!is.na(zuk_match_quantile_levels(c(0.1, 0.5, 0.9), levels))))
})

test_that("Chronos-2 configuration accepts exactly the pinned variants", {
  expect_invisible(validate_chronos2_config(chronos2_pinned_config("base")))
  expect_invisible(validate_chronos2_config(chronos2_pinned_config("small")))
  # The catalogue rows and the validator agree on each trained grid.
  expect_equal(chronos2_variants()$base$quantiles,
               zuk_catalogue_get("amazon/chronos-2")$quantile_levels)
  expect_equal(chronos2_variants()$small$quantiles,
               zuk_catalogue_get("autogluon/chronos-2-small")$quantile_levels)

  # Hybrids load as tensors of plausible shapes and compute nonsense, so each
  # is refused: the small widths with the base head, the base widths with the
  # small depth, and the small head on the base model.
  hybrids <- list(
    within(chronos2_pinned_config("small"), quantiles <- chronos2_variants()$base$quantiles),
    within(chronos2_pinned_config("base"), num_layers <- 6L),
    within(chronos2_pinned_config("base"), quantiles <- chronos2_variants()$small$quantiles),
    within(chronos2_pinned_config("small"), num_heads <- 12L),
    within(chronos2_pinned_config("small"), is_gated_act <- TRUE)
  )
  for (config in hybrids) {
    expect_error(validate_chronos2_config(config), class = "zuk_error_checkpoint")
  }
})

test_that("TTM scaffold advertises capabilities but defers the forward pass", {
  model <- ttm_constructor(list(context_length = 1536L))
  expect_identical(model$architecture, "ttm")
  caps <- zuk_capabilities(model)
  expect_identical(caps$max_context, 1536L)
  expect_identical(caps$quantiles, "none")
  expect_false(caps$multivariate)
  expect_false(caps$past_covariates)
  expect_false(caps$future_covariates)
  expect_false(caps$fine_tunable)
  expect_identical(caps$license, "Apache-2.0")
  # Numerical port not done: forward pass must error, not fabricate output.
  expect_error(model$predict_fn(1:10, 3, c(0.1, 0.5, 0.9)),
               class = "zuk_error_capability")
})

test_that("TimesFM advertises only executable contract-v1 capabilities", {
  config <- timesfm_test_config()
  caps <- timesfm_capabilities(config)
  expect_identical(caps$max_context, 16256L)
  expect_identical(caps$max_horizon, 1024)
  expect_false(caps$multivariate)
  expect_false(caps$past_covariates)
  expect_false(caps$future_covariates)
  expect_false(caps$fine_tunable)
  expect_identical(caps$quantiles, "native")
  expect_identical(caps$license, "Apache-2.0")
})

test_that("TimesFM output channels are derived, not hardcoded", {
  layout <- timesfm_channel_layout(timesfm_test_config())
  # Channel 1 is the point forecast; 2..10 are the trained quantiles ascending,
  # so the median (0.5) is channel 6 and the crossing repair works outwards.
  expect_identical(layout$outputs, 10L)
  expect_identical(layout$quantile_channels, 2:10)
  expect_identical(layout$median_channel, 6L)
  expect_identical(layout$lower_channels, 2:5)
  expect_identical(layout$upper_channels, 7:10)
})

test_that("usable context shrinks as the horizon claims output blocks", {
  config <- timesfm_test_config()
  # 16,384 positions cover context and forecast together; the horizon rounds up
  # to whole 128-value blocks. max_context reports the best case only.
  expect_identical(timesfm_usable_context(1L, config), 16256L)
  expect_identical(timesfm_usable_context(128L, config), 16256L)
  expect_identical(timesfm_usable_context(129L, config), 16128L)
  expect_identical(timesfm_usable_context(1024L, config), 15360L)
  expect_identical(
    timesfm_capabilities(config)$max_context,
    timesfm_usable_context(1L, config)
  )
})

test_that("context truncation is per series, not per batch", {
  config <- timesfm_test_config()

  # A long series forecast at h = 6 keeps 16,000 observations. Batching it
  # beside a h = 1024 request must not shorten it: a forecast may not depend on
  # which other series happen to share its batch.
  long <- as.numeric(seq_len(16000L))
  alone <- timesfm_prepare_batch(list(long), 6L, config)
  together <- timesfm_prepare_batch(list(long, 1:10), c(6L, 1024L), config)

  observed_alone <- as.numeric(alone$inputs[1, ][!as.logical(alone$masks[1, ])])
  observed_together <- as.numeric(
    together$inputs[1, ][!as.logical(together$masks[1, ])]
  )
  expect_identical(length(observed_alone), 16000L)
  expect_equal(observed_together, observed_alone)

  # The horizon that does bind is the series' own.
  clipped <- timesfm_prepare_batch(list(long), 1024L, config)
  expect_identical(
    sum(!as.logical(clipped$masks[1, ])),
    timesfm_usable_context(1024L, config)
  )
})

test_that("a horizon leaving no room for context is refused", {
  config <- timesfm_test_config()
  config$context_length <- 256L
  error <- expect_error(
    timesfm_prepare_batch(list(1:10), 256L, config),
    class = "zuk_error_capability"
  )
  expect_identical(error$capability, "horizon")
})

test_that("TimesFM rejects missing weights and incompatible variants", {
  config <- timesfm_test_config()
  expect_error(timesfm_constructor(config), class = "zuk_error_checkpoint")

  config$hidden_size <- 64L
  error <- expect_error(
    validate_timesfm_config(config),
    class = "zuk_error_checkpoint"
  )
  expect_identical(error$tensor, "config.json")
})

test_that("every pinned TimesFM config field is refused when perturbed alone", {
  # The constructor validates the config before it asks for weights, so a
  # perturbation that passed would be refused for the missing weights
  # instead, with no tensor named (#71).
  config <- timesfm_test_config()
  perturbations <- list(
    list("hidden_size", 640L), list("intermediate_size", 2560L),
    list("head_dim", 64L), list("num_attention_heads", 8L),
    list("num_hidden_layers", 10L), list("patch_length", 16L),
    list("horizon_length", 64L), list("quantile_horizon_length", 512L),
    list("context_length", 8192L), list("context_length", 16384.5),
    list("hidden_size", "1280"), list("quantiles", c(0.1, 0.5, 0.9)),
    list("quantiles", "0.1"), list("rms_norm_eps", 1e-5), list("rms_norm_eps", 0),
    list("rms_norm_eps", -1e-6), list("rms_norm_eps", "1e-6"),
    list("rms_norm_eps", c(1e-6, 1e-6))
  )
  for (perturbation in perturbations) {
    field <- perturbation[[1]]
    info <- paste(field, "=", deparse(perturbation[[2]]))
    variant <- config
    variant[[field]] <- perturbation[[2]]
    error <- expect_error(timesfm_constructor(variant),
                          class = "zuk_error_checkpoint", info = info)
    expect_identical(error$tensor, "config.json", info = info)
  }
})

test_that("a TimesFM config field left out takes its pinned value", {
  # The inference code reads these fields directly, so validation hands it
  # the pinned value rather than a NULL (#71).
  config <- timesfm_test_config()
  fields <- c("hidden_size", "intermediate_size", "head_dim", "num_attention_heads",
              "num_hidden_layers", "patch_length", "horizon_length",
              "quantile_horizon_length", "context_length", "quantiles", "rms_norm_eps")
  validated <- validate_timesfm_config(config[setdiff(names(config), fields)])
  expect_identical(validated[fields], config[fields])
})
