# Portions derived from Toto 2.0, Copyright 2026 Datadog, Inc.
# Translated and modified for R by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Native Toto 2.0 4M architecture entry point.

toto_config_value <- function(config, name, default) {
  value <- config[[name]] %||% default
  if (length(value) != 1L || !is.numeric(value) || is.na(value) ||
      !is.finite(value) || value <= 0 || value != floor(value)) {
    zuk_abort_checkpoint(
      "Toto config field {.val {name}} must be one positive integer.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = "one positive integer",
      actual = value
    )
  }
  as.integer(value)
}

# The checkpoint's trained context length is not stored anywhere, but it is
# recoverable: upstream derives `residual_attn_ratio` as sqrt(S / log S) with
# S = context_length / patch_size. Inverting the stored constant reproduces
# S = 128 exactly in double precision, so the same arithmetic both recovers the
# value and validates that this is the configuration the port was written for.
toto_context_length <- function(config) {
  patch <- as.integer(config$patch_size %||% 32L)
  ratio <- config$residual_attn_ratio
  expected <- sqrt(128 / log(128))
  if (!is.numeric(ratio) || !isTRUE(all.equal(as.numeric(ratio), expected))) {
    zuk_abort_checkpoint(
      c(
        "This Toto checkpoint variant is not compatible with the native port.",
        "i" = "Only the pinned Toto 2.0 4M configuration is supported."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = expected,
      actual = ratio
    )
  }
  128L * patch
}

validate_toto_config <- function(config) {
  actual <- list(
    d_model = toto_config_value(config, "d_model", 256L),
    d_ff = toto_config_value(config, "d_ff", 688L),
    num_heads = toto_config_value(config, "num_heads", 4L),
    num_layers = toto_config_value(config, "num_layers", 4L),
    qk_dim = toto_config_value(config, "qk_dim", 64L),
    v_dim = toto_config_value(config, "v_dim", 64L),
    patch_size = toto_config_value(config, "patch_size", 32L),
    num_output_patches = toto_config_value(config, "num_output_patches", 1L),
    layer_group_size = toto_config_value(config, "layer_group_size", 4L),
    num_variate_layers_per_group = toto_config_value(
      config, "num_variate_layers_per_group", 1L
    )
  )
  expected <- list(
    d_model = 256L, d_ff = 688L, num_heads = 4L, num_layers = 4L,
    qk_dim = 64L, v_dim = 64L, patch_size = 32L, num_output_patches = 1L,
    layer_group_size = 4L, num_variate_layers_per_group = 1L
  )
  # Each of these silently changes the arithmetic rather than the shapes, so
  # they are checked rather than assumed: unit scaling is not optional, the
  # normalization carries no weights, per-dimension query scaling is on, and
  # the rotary path is xPos rather than plain RoPE.
  flags <- list(
    use_xpos = isTRUE(config$use_xpos %||% FALSE),
    per_dim_scale = isTRUE(config$per_dim_scale %||% FALSE),
    pre_norm = isTRUE(config$pre_norm %||% FALSE),
    attn_bias = isTRUE(config$attn_bias %||% FALSE),
    mlp_bias = isFALSE(config$mlp_bias %||% TRUE),
    qk_norm = isFALSE(config$qk_norm %||% TRUE),
    norm_include_weight = isFALSE(config$norm_include_weight %||% TRUE),
    variate_layer_last = isFALSE(config$variate_layer_first %||% TRUE)
  )
  wrong <- names(expected)[vapply(
    names(expected),
    function(name) !identical(actual[[name]], expected[[name]]),
    logical(1)
  )]
  bad_flags <- names(flags)[!vapply(flags, isTRUE, logical(1))]
  # Pinned numbers that change the arithmetic but no shape (#67): the RMS
  # norm's epsilon and the trained quantile grid.
  pinned <- list(norm_eps = 1e-4, quantiles = seq(0.1, 0.9, by = 0.1))
  numbers <- lapply(names(pinned), function(name) config[[name]] %||% pinned[[name]])
  names(numbers) <- names(pinned)
  bad_numbers <- names(pinned)[!vapply(names(pinned), function(name) {
    is.numeric(numbers[[name]]) &&
      isTRUE(all.equal(as.numeric(numbers[[name]]), pinned[[name]]))
  }, logical(1))]
  if (length(wrong) || length(bad_flags) || length(bad_numbers)) {
    zuk_abort_checkpoint(
      c(
        "This Toto checkpoint variant is not compatible with the native port.",
        "i" = "Only the pinned Toto 2.0 4M configuration is supported."
      ),
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      tensor = "config.json",
      expected = c(expected, pinned),
      actual = c(actual, numbers, list(flags = bad_flags))
    )
  }
  # The graph reads these fields, so a field left out takes its pinned value
  # rather than reaching the graph as NULL.
  config[names(actual)] <- actual
  config[names(pinned)] <- lapply(numbers, as.numeric)
  invisible(config)
}

toto_capabilities <- function(config) {
  new_zuk_capabilities(
    architecture      = "toto2",
    max_context       = as.integer(config$context_length),
    # This port decodes in a single pass. Upstream chunks longer horizons into
    # blocks of `decode_block_size` and feeds medians back between them, which
    # is a different computation and is deliberately not implemented here, so
    # the declared ceiling is the largest horizon one block covers. Requesting
    # more is refused rather than silently decoded outside the trained regime.
    max_horizon       = 768L,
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

toto_constructor <- function(config, weights = NULL) {
  zuk_require_namespace("zulm", reason = "It is the tensor runtime for native Toto inference.")
  config <- validate_toto_config(config)
  config$context_length <- toto_context_length(config)
  if (is.null(weights)) {
    zuk_abort_checkpoint(
      "Native Toto construction requires checkpoint weights.",
      model_id = config$model_id %||% NA_character_,
      revision = config$revision %||% NA_character_,
      expected = "a complete named state dict",
      actual = NULL
    )
  }
  runtime <- toto_zulm_runtime(config, weights)
  # The store holds f32 copies; the double arrays are not needed again, and
  # the closures below would otherwise keep them alive beside it (#60).
  weights <- NULL
  # zulm is CPU-only, and zuk_pretrained() resolves every device request to
  # the CPU (zuk_resolve_device()), so the handle records the device it runs on.
  device <- "cpu"
  config$device <- device

  predict_batch <- function(contexts, horizons, quantile_levels,
                            device = config$device) {
    if (!identical(as.character(device), as.character(config$device))) {
      zuk_abort_device(
        c(
          "Inference device {.val {device}} differs from the loaded Toto handle.",
          "i" = "Toto runs on zulm, which is CPU-only: use {.val cpu}."
        ),
        requested_device = device,
        resolved_device = config$device
      )
    }
    toto_zulm_predict_batch(runtime, contexts, horizons, quantile_levels, config)
  }
  predict_one <- function(context, h, quantile_levels) {
    predict_batch(list(context), as.integer(h), quantile_levels, device)[[1]]
  }

  new_zuk_model(
    architecture = "toto2",
    config = config,
    capabilities = toto_capabilities(config),
    predict_fn = predict_one,
    predict_batch_fn = predict_batch,
    model_id = config$model_id %||% NA_character_,
    revision = config$revision %||% NA_character_,
    device = device,
    params = runtime$store$params
  )
}
