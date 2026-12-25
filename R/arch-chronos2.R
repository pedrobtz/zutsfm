# Portions derived from Chronos-2, Copyright Amazon.com, Inc. or its affiliates.
# Translated and modified for R by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Native Chronos-2 architecture entry point. The first architecture written
# against contract 1.1, so the first that can be handed grouped inputs.

chronos2_config_value <- function(config, name, default) {
  value <- config[[name]] %||% default
  if (length(value) != 1L || !is.numeric(value) || is.na(value) ||
      !is.finite(value) || value <= 0 || value != floor(value)) {
    zuk_abort_checkpoint(
      "Chronos-2 config field {.val {name}} must be one positive integer.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json", expected = "one positive integer", actual = value
    )
  }
  as.integer(value)
}

chronos2_config_number <- function(config, name, default) {
  value <- config[[name]] %||% default
  if (length(value) != 1L || !is.numeric(value) || is.na(value) ||
      !is.finite(value) || value <= 0) {
    zuk_abort_checkpoint(
      "Chronos-2 config field {.val {name}} must be one positive number.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json", expected = "one positive number", actual = value
    )
  }
  as.numeric(value)
}

chronos2_quantiles <- function() {
  c(0.01, seq(0.05, 0.95, by = 0.05), 0.99)
}

# The pinned checkpoints of this architecture. They share every arithmetic
# setting and differ only in width, depth, and the trained quantile grid, so a
# configuration is accepted only if its shape matches one of them exactly: a
# hybrid, such as the small widths with the base quantile head, is refused.
# The last five shared fields are pinned too. The norm epsilon, the rotary
# base and the time encoding's divisor change the arithmetic without changing
# a shape, and the graph takes the register token from row 1 of the two-row
# `shared` table: a checkpoint with another value would load cleanly and
# compute a different forecast.
chronos2_variants <- function() {
  shared <- list(
    d_kv = 64L, input_patch_size = 16L, output_patch_size = 16L,
    input_patch_stride = 16L, context_length = 8192L, max_output_patches = 64L,
    layer_norm_epsilon = 1e-6, rope_theta = 10000, time_encoding_scale = 8192,
    vocab_size = 2L, reg_token_id = 1L
  )
  list(
    # amazon/chronos-2 at 29ec3766.
    base = c(
      list(d_model = 768L, d_ff = 3072L, num_heads = 12L, num_layers = 12L),
      shared, list(quantiles = chronos2_quantiles())
    ),
    # autogluon/chronos-2-small at ddec0131.
    small = c(
      list(d_model = 512L, d_ff = 2048L, num_heads = 8L, num_layers = 6L),
      shared,
      list(quantiles = c(0.01, 0.05, seq(0.1, 0.9, by = 0.1), 0.95, 0.99))
    )
  )
}

validate_chronos2_config <- function(config) {
  actual <- list(
    d_model = chronos2_config_value(config, "d_model", 768L),
    d_ff = chronos2_config_value(config, "d_ff", 3072L),
    num_heads = chronos2_config_value(config, "num_heads", 12L),
    num_layers = chronos2_config_value(config, "num_layers", 12L),
    d_kv = chronos2_config_value(config, "d_kv", 64L),
    input_patch_size = chronos2_config_value(config, "input_patch_size", 16L),
    output_patch_size = chronos2_config_value(config, "output_patch_size", 16L),
    input_patch_stride = chronos2_config_value(config, "input_patch_stride", 16L),
    context_length = chronos2_config_value(config, "context_length", 8192L),
    max_output_patches = chronos2_config_value(config, "max_output_patches", 64L),
    layer_norm_epsilon = chronos2_config_number(config, "layer_norm_epsilon", 1e-6),
    rope_theta = chronos2_config_number(config, "rope_theta", 10000),
    time_encoding_scale = chronos2_config_number(
      config, "time_encoding_scale", config$context_length %||% 8192
    ),
    vocab_size = chronos2_config_value(config, "vocab_size", 2L),
    reg_token_id = chronos2_config_value(config, "reg_token_id", 1L),
    quantiles = as.numeric(config$quantiles %||% chronos2_quantiles())
  )
  # These change the arithmetic without changing a shape, so they are checked
  # rather than assumed: a gated activation, a missing register token, or
  # scaling without arcsinh would all load cleanly and compute the wrong answer.
  flags <- list(
    relu_activation = identical(as.character(config$dense_act_fn %||% ""), "relu"),
    not_gated = isFALSE(config$is_gated_act %||% TRUE),
    use_arcsinh = isTRUE(config$use_arcsinh %||% FALSE),
    use_reg_token = isTRUE(config$use_reg_token %||% FALSE)
  )
  bad_flags <- names(flags)[!vapply(flags, isTRUE, logical(1))]
  matches <- vapply(chronos2_variants(), function(expected) {
    all(vapply(names(expected), function(name) {
      if (identical(name, "quantiles")) {
        length(actual$quantiles) == length(expected$quantiles) &&
          isTRUE(all.equal(actual$quantiles, expected$quantiles))
      } else {
        identical(actual[[name]], expected[[name]])
      }
    }, logical(1)))
  }, logical(1))
  if (!any(matches) || length(bad_flags)) {
    zuk_abort_checkpoint(
      c(
        "This Chronos-2 checkpoint variant is not compatible with the native port.",
        "i" = "Only the pinned Chronos-2 configurations are supported: {.val {names(chronos2_variants())}}."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = chronos2_variants(),
      actual = c(actual, list(flags = bad_flags))
    )
  }
  invisible(config)
}

chronos2_capabilities <- function(config) {
  new_zuk_capabilities(
    architecture      = "chronos2",
    max_context       = as.integer(config$context_length),
    # The head emits `max_output_patches` patches in one pass, so the horizon
    # ceiling is a property of the checkpoint rather than a policy choice.
    max_horizon       = as.integer(config$max_output_patches) *
                          as.integer(config$output_patch_size),
    quantiles         = "native",
    quantile_levels   = as.numeric(config$quantiles %||% chronos2_quantiles()),
    # The first architecture to declare these. Every series is a row and
    # `group_ids` ties rows into a task, so multivariate targets and covariates
    # are one mechanism rather than three.
    multivariate      = TRUE,
    past_covariates   = TRUE,
    future_covariates = TRUE,
    samples           = FALSE,
    static_covariates = FALSE,
    fine_tunable      = FALSE,
    license           = "Apache-2.0"
  )
}

chronos2_constructor <- function(config, weights = NULL) {
  zuk_require_namespace("zulm", reason = "It is the tensor runtime for native Chronos-2 inference.")
  # The Hub config nests the forecasting settings; flatten them so one record
  # describes the checkpoint.
  if (!is.null(config$chronos_config)) {
    nested <- config$chronos_config
    # A JSON object parses to a named list; anything else is a malformed file.
    if (!is.list(nested) || is.data.frame(nested) ||
        (length(nested) && (is.null(names(nested)) || !all(nzchar(names(nested)))))) {
      zuk_abort_checkpoint(
        "Chronos-2 config field {.val chronos_config} must be a JSON object.",
        model_id = config$model_id %||% NA_character_,
        revision = config$revision %||% NA_character_,
        tensor = "config.json", expected = "a JSON object",
        actual = class(nested)
      )
    }
    config$chronos_config <- NULL
    config <- utils::modifyList(config, nested)
  }
  config$quantiles <- as.numeric(config$quantiles %||% chronos2_quantiles())
  # Upstream's defaults, which are also the pinned values, so that the graph
  # reads the settings the validator checked rather than a missing field.
  config$time_encoding_scale <- config$time_encoding_scale %||% config$context_length
  config$layer_norm_epsilon <- config$layer_norm_epsilon %||% 1e-6
  config$rope_theta <- config$rope_theta %||% 10000
  validate_chronos2_config(config)
  for (field in c("time_encoding_scale", "layer_norm_epsilon", "rope_theta")) {
    config[[field]] <- as.numeric(config[[field]])
  }
  if (is.null(weights)) {
    zuk_abort_checkpoint(
      "Native Chronos-2 construction requires checkpoint weights.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      expected = "a complete named state dict", actual = NULL
    )
  }
  runtime <- chronos2_zulm_runtime(config, weights)
  # The store holds f32 copies; the double arrays are not needed again, and
  # the closures below would otherwise keep them alive (213 MB for
  # chronos-2-small).
  weights <- NULL
  # zulm is CPU-only, and zuk_pretrained() resolves every device request to
  # the CPU (zuk_resolve_device()), so the handle records the device it runs on.
  device <- "cpu"
  config$device <- device

  predict_batch <- function(contexts, horizons, quantile_levels,
                            device = config$device, groups = NULL) {
    if (!identical(as.character(device), as.character(config$device))) {
      zuk_abort_device(
        c(
          "Inference device {.val {device}} differs from the loaded Chronos-2 handle.",
          "i" = "Chronos-2 runs on zulm, which is CPU-only: use {.val cpu}."
        ),
        requested_device = device, resolved_device = config$device
      )
    }
    chronos2_zulm_predict_batch(runtime, contexts, horizons, quantile_levels,
                                config, groups)
  }
  predict_one <- function(context, h, quantile_levels) {
    predict_batch(list(context), as.integer(h), quantile_levels, device)[[1]]
  }

  new_zuk_model(
    architecture = "chronos2",
    config = config,
    capabilities = chronos2_capabilities(config),
    predict_fn = predict_one,
    predict_batch_fn = predict_batch,
    model_id = config$model_id %||% NA_character_,
    revision = config$revision %||% NA_character_,
    device = device,
    params = runtime$store,
    contract_version = "1.1.0"
  )
}
