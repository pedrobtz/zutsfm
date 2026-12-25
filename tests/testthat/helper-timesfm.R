# A tiny TimesFM of the same shape as the real one: same layers, same tensor
# layout, same decode path, ~31k parameters instead of 231M. Structural
# invariants --- flip antisymmetry, batch/loop agreement, determinism, the
# positivity clamp, the key-value cache --- hold for any weights, so they are
# checked here on every platform instead of only where the 925 MB checkpoint
# is cached. It runs on zulm, so no LibTorch is needed either.
timesfm_synthetic_config <- function() {
  list(
    architecture = "timesfm",
    model_id = "synthetic/timesfm",
    revision = strrep("b", 40L),
    device = "cpu",
    hidden_size = 32L,
    intermediate_size = 32L,
    head_dim = 8L,
    num_attention_heads = 4L,
    num_hidden_layers = 2L,
    patch_length = 4L,
    horizon_length = 8L,
    quantile_horizon_length = 32L,
    context_length = 64L,
    quantiles = seq(0.1, 0.9, by = 0.1),
    rms_norm_eps = 1e-6
  )
}

# Arrays in the layout zulm::zl_safetensors_read() returns: a checkpoint
# tensor of shape c(out, in) is the array c(in, out). Small weights keep the
# untrained forward pass in a numerically sane range.
timesfm_synthetic_weights <- function(config = timesfm_synthetic_config(),
                                      seed = 20260814L, sd = 0.05) {
  spec <- timesfm_expected_state_spec(config)
  withr::with_seed(seed, lapply(spec, function(shape) {
    array(stats::rnorm(prod(shape), sd = sd), rev(shape))
  }))
}

# The network on zulm, without the constructor, which refuses any
# configuration but the pinned one.
timesfm_synthetic_runtime <- function(config = timesfm_synthetic_config(), ...) {
  timesfm_zulm_runtime(config, timesfm_synthetic_weights(config, ...))
}

# The synthetic runtime as a model handle, so the engine's own truncation can
# be checked against it. Its max_context is 56: 64 positions less one 8-value
# output block.
timesfm_synthetic_model <- function(config = timesfm_synthetic_config()) {
  runtime <- timesfm_synthetic_runtime(config)
  new_zuk_model(
    architecture = "timesfm",
    config = config,
    capabilities = timesfm_capabilities(config),
    predict_fn = function(context, h, quantile_levels) {
      timesfm_predict_batch(runtime, list(context), h, quantile_levels, config)[[1]]
    },
    predict_batch_fn = function(contexts, horizons, quantile_levels, device) {
      timesfm_predict_batch(runtime, contexts, horizons, quantile_levels, config)
    },
    model_id = config$model_id,
    revision = config$revision
  )
}

timesfm_test_config <- function() {
  list(
    architecture = "timesfm",
    model_id = "fixture/timesfm",
    revision = strrep("a", 40L),
    device = "cpu",
    hidden_size = 1280L,
    intermediate_size = 1280L,
    head_dim = 80L,
    num_attention_heads = 16L,
    num_hidden_layers = 20L,
    patch_length = 32L,
    horizon_length = 128L,
    quantile_horizon_length = 1024L,
    context_length = 16384L,
    quantiles = seq(0.1, 0.9, by = 0.1),
    rms_norm_eps = 1e-6
  )
}
