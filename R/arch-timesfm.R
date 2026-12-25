# Portions derived from TimesFM, Copyright 2025 Google LLC.
# Translated and modified for R/zulm by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Native TimesFM 2.5 architecture entry point.

timesfm_config_value <- function(config, name, default) {
  value <- config[[name]] %||% default
  if (length(value) != 1L || !is.numeric(value) || is.na(value) ||
      !is.finite(value) || value <= 0 || value != floor(value)) {
    zuk_abort_checkpoint(
      "TimesFM config field {.val {name}} must be one positive integer.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = "one positive integer",
      actual = value
    )
  }
  as.integer(value)
}

validate_timesfm_config <- function(config) {
  actual <- list(
    hidden_size = timesfm_config_value(config, "hidden_size", 1280L),
    intermediate_size = timesfm_config_value(config, "intermediate_size", 1280L),
    head_dim = timesfm_config_value(config, "head_dim", 80L),
    num_attention_heads = timesfm_config_value(config, "num_attention_heads", 16L),
    num_hidden_layers = timesfm_config_value(config, "num_hidden_layers", 20L),
    patch_length = timesfm_config_value(config, "patch_length", 32L),
    horizon_length = timesfm_config_value(config, "horizon_length", 128L),
    quantile_horizon_length = timesfm_config_value(
      config, "quantile_horizon_length", 1024L
    ),
    context_length = timesfm_config_value(config, "context_length", 16384L)
  )
  expected <- list(
    hidden_size = 1280L,
    intermediate_size = 1280L,
    head_dim = 80L,
    num_attention_heads = 16L,
    num_hidden_layers = 20L,
    patch_length = 32L,
    horizon_length = 128L,
    quantile_horizon_length = 1024L,
    context_length = 16384L
  )
  wrong <- names(expected)[vapply(
    names(expected),
    function(name) !identical(actual[[name]], expected[[name]]),
    logical(1)
  )]
  # Pinned numbers that change the arithmetic but no shape: the trained
  # quantile grid and the RMS norm's epsilon.
  pinned <- list(quantiles = seq(0.1, 0.9, by = 0.1), rms_norm_eps = 1e-6)
  numbers <- lapply(names(pinned), function(name) config[[name]] %||% pinned[[name]])
  names(numbers) <- names(pinned)
  bad_numbers <- names(pinned)[!vapply(names(pinned), function(name) {
    is.numeric(numbers[[name]]) &&
      isTRUE(all.equal(as.numeric(numbers[[name]]), pinned[[name]]))
  }, logical(1))]
  if (length(wrong) || length(bad_numbers)) {
    zuk_abort_checkpoint(
      c(
        "This TimesFM checkpoint variant is not compatible with the native port.",
        "i" = "Only the pinned TimesFM 2.5 200M configuration is supported."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = c(expected, pinned),
      actual = c(actual, numbers)
    )
  }
  # The inference code reads these fields directly, so a field left out
  # takes its pinned value rather than reaching it as NULL (#71).
  config[names(actual)] <- actual
  config[names(pinned)] <- lapply(numbers, as.numeric)
  invisible(config)
}

timesfm_capabilities <- function(config) {
  # max_context is the best case: the checkpoint's 16,384 positions cover the
  # context *and* the forecast, and every request consumes at least one complete
  # 128-value output block. Longer horizons round up to further whole blocks, so
  # the history actually used is `context_length - round_up(h, horizon_length)`
  # --- see timesfm_usable_context(), which the forward pass applies per series.
  # At the maximum horizon of 1,024 that leaves 15,360 observations.
  context_limit <- as.integer(config$context_length %||% 16384L)
  output_patch <- as.integer(config$horizon_length %||% 128L)
  new_zuk_capabilities(
    architecture      = "timesfm",
    max_context       = context_limit - output_patch,
    max_horizon       = as.integer(config$quantile_horizon_length %||% 1024L),
    quantiles         = "native",
    quantile_levels   = as.numeric(config$quantiles %||% seq(0.1, 0.9, by = 0.1)),
    multivariate      = FALSE,
    samples           = FALSE,
    past_covariates   = FALSE,
    future_covariates = FALSE,
    static_covariates = FALSE,
    fine_tunable      = FALSE,
    license           = "Apache-2.0"
  )
}

timesfm_constructor <- function(config, weights = NULL) {
  zuk_require_namespace("zulm", reason = "It is the tensor runtime for native TimesFM inference.")
  config <- validate_timesfm_config(config)
  if (is.null(weights)) {
    zuk_abort_checkpoint(
      "Native TimesFM construction requires checkpoint weights.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      expected = "a complete named state dict",
      actual = NULL
    )
  }
  runtime <- timesfm_zulm_runtime(config, weights)
  # The store holds f32 copies; the double arrays are not needed again, and
  # the closures below would otherwise keep all 1.85 GB of them alive.
  weights <- NULL
  # zulm is CPU-only, and zuk_pretrained() resolves every device request to
  # the CPU (zuk_resolve_device()), so the handle records the device it runs on.
  device <- "cpu"
  config$device <- device
  caps <- timesfm_capabilities(config)

  predict_batch <- function(contexts, horizons, quantile_levels,
                            device = config$device) {
    if (!identical(as.character(device), as.character(config$device))) {
      zuk_abort_device(
        c(
          "Inference device {.val {device}} differs from the loaded TimesFM handle.",
          "i" = "TimesFM runs on zulm, which is CPU-only: use {.val cpu}."
        ),
        requested_device = device,
        resolved_device = config$device
      )
    }
    timesfm_predict_batch(runtime, contexts, horizons, quantile_levels, config)
  }
  predict_one <- function(context, h, quantile_levels) {
    predict_batch(list(context), as.integer(h), quantile_levels, device)[[1]]
  }

  new_zuk_model(
    architecture = "timesfm",
    config = config,
    capabilities = caps,
    predict_fn = predict_one,
    predict_batch_fn = predict_batch,
    model_id = config$model_id %||% NA_character_,
    revision = config$revision %||% NA_character_,
    device = device,
    params = runtime$store
  )
}
