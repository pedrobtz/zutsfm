# Helpers for the Chronos-2 parity tests (test-parity-chronos2.R). They live
# here rather than in the test file because `devtools::test(shuffle = TRUE)`
# reorders a file's top-level expressions, so a test could run before the
# function it calls had been defined.

# Every pinned checkpoint, its revision, and where its fixtures live.
chronos2_checkpoints <- function() {
  list(
    "amazon/chronos-2" = list(
      revision = "29ec3766d36d6f73f0696f85560a422f50e8498c",
      dir = test_path("fixtures", "chronos2")
    ),
    "autogluon/chronos-2-small" = list(
      revision = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
      dir = test_path("fixtures", "chronos2", "small")
    )
  )
}

# Each checkpoint must carry a fixture for every required input mode: the
# exit gate is "every mode", so a missing file is a failure, not a skip.
chronos2_required_fixtures <- function() {
  c("typical", "short_context", "long_horizon", "mixed_sign", "flat_context",
    "independent_batch", "future_covariate", "multivariate", "past_covariate",
    "long_context", "context_truncation")
}

# Chronos-2 runs on zulm, so its checkpoint tests need no LibTorch.
skip_unless_chronos2_checkpoint <- function() {
  skip_unless_checkpoint("chronos2")
  skip_if_not_installed("jsonlite")
}

read_chronos2_fixture <- function(path) {
  fixture <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  fixture$contexts <- lapply(fixture$context_files, function(file) {
    full <- file.path(dirname(path), file)
    readBin(full, "numeric", n = file.size(full) %/% 4L, size = 4L, endian = "little")
  })
  fixture
}

chronos2_fixture <- function(model_id, name) {
  read_chronos2_fixture(
    file.path(chronos2_checkpoints()[[model_id]]$dir, paste0(name, ".json"))
  )
}

# One constructed module per checkpoint for the whole file: the base model
# takes seconds to build, and every test here only reads from it.
chronos2_models <- new.env(parent = emptyenv())

chronos2_checkpoint_model <- function(model_id) {
  if (!is.null(chronos2_models[[model_id]])) return(chronos2_models[[model_id]])
  revision <- chronos2_checkpoints()[[model_id]]$revision
  paths <- vapply(
    c("config.json", "model.safetensors"),
    function(file) hfhub::hub_download(model_id, file, revision = revision),
    character(1)
  )
  config <- jsonlite::fromJSON(paths[["config.json"]])
  config$model_id <- model_id
  config$revision <- revision
  config$device <- "cpu"
  model <- chronos2_constructor(
    config, zulm::zl_safetensors_read(paths[["model.safetensors"]])
  )
  assign(model_id, model, envir = chronos2_models)
  model
}

fixture_groups <- function(fixture) {
  list(
    id = unlist(fixture$group_ids),
    target = unlist(fixture$targets),
    future = lapply(fixture$future, function(values) {
      if (!length(values)) NULL else unlist(values)
    })
  )
}

# The fixtures hold the reference's raw quantile heads, which cross on many
# series (11 of 13 for the base checkpoint, 5 of 13 for the small one). The
# port sorts each step over the trained grid (#52), so by default a fixture
# is compared after the same repair; `repaired = FALSE` gives the raw head,
# for the test that checks the head before the repair.
expected_matrix <- function(fixture, series, repaired = TRUE) {
  expected <- matrix(unlist(fixture$expected_quantiles[[series]]),
                     nrow = as.integer(fixture$horizon), byrow = TRUE)
  if (repaired) t(apply(expected, 1L, sort)) else expected
}

predict_fixture <- function(model, fixture, groups = fixture_groups(fixture),
                            contexts = fixture$contexts,
                            levels = unlist(fixture$quantile_levels)) {
  model$predict_batch_fn(
    contexts, rep(as.integer(fixture$horizon), length(contexts)), levels,
    device = "cpu", groups = groups
  )
}

# ---- synthetic weights (test-chronos2-synthetic.R) --------------------------
#
# Chronos-2 at reduced dimensions, with random weights instead of trained
# ones, so its state layout and structural invariants run on every leg with
# no download. Unlike Toto's helper this one is reduced: the pinned
# checkpoints are 478 MB and 120 MB, and validate_chronos2_config() admits
# their dimensions only. chronos2_synthetic_model() therefore builds through
# chronos2_constructor() with that one validator mocked out, so the
# flattening, the store's name and shape checks, the graph and the
# prediction path are the real ones. The validator has its own tests, on the
# pinned configurations (test-architectures.R).
#
# The attention width (num_heads * d_kv = 16) differs from d_model (24) on
# purpose: in both checkpoints they are equal, so a layout that swapped them
# would pass on the real weights and fail here.
chronos2_synthetic_config <- function() {
  list(
    architecture = "chronos2",
    model_id = "synthetic/chronos-2",
    revision = strrep("c", 40L),
    device = "cpu",
    d_model = 24L,
    d_ff = 40L,
    num_heads = 2L,
    d_kv = 8L,
    num_layers = 2L,
    vocab_size = 2L,
    reg_token_id = 1L,
    layer_norm_epsilon = 1e-6,
    rope_theta = 10000,
    dense_act_fn = "relu",
    is_gated_act = FALSE,
    chronos_config = list(
      context_length = 8192L,
      input_patch_size = 16L,
      input_patch_stride = 16L,
      output_patch_size = 16L,
      max_output_patches = 64L,
      quantiles = c(0.01, 0.05, seq(0.1, 0.9, by = 0.1), 0.95, 0.99),
      time_encoding_scale = 8192L,
      use_arcsinh = TRUE,
      use_reg_token = TRUE
    )
  )
}

# The checkpoint's tensor shapes, row-major [out, in] as the safetensors
# header records them. Written out here from the configuration rather than
# taken from R/chronos2-state.R, so that the store's map and expected shapes
# are compared with an independent account of the layout.
chronos2_synthetic_shapes <- function(config = chronos2_synthetic_config()) {
  chronos <- config$chronos_config
  d <- as.integer(config$d_model)
  ff <- as.integer(config$d_ff)
  inner <- as.integer(config$num_heads) * as.integer(config$d_kv)
  inputs <- 3L * as.integer(chronos$input_patch_size)
  outputs <- as.integer(chronos$output_patch_size) * length(chronos$quantiles)
  embedding <- function(prefix, n_in, n_out) {
    stats::setNames(
      list(c(ff, n_in), ff, c(n_out, ff), n_out, c(n_out, n_in), n_out),
      paste0(prefix, c(".hidden_layer.weight", ".hidden_layer.bias",
                       ".output_layer.weight", ".output_layer.bias",
                       ".residual_layer.weight", ".residual_layer.bias"))
    )
  }
  shapes <- c(
    embedding("input_patch_embedding", inputs, d),
    embedding("output_patch_embedding", d, outputs),
    list("shared.weight" = c(as.integer(config$vocab_size), d),
         "encoder.final_layer_norm.weight" = d)
  )
  for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
    block <- sprintf("encoder.block.%d.layer.", idx)
    attention <- function(sub) {
      stats::setNames(
        list(c(inner, d), c(inner, d), c(inner, d), c(d, inner), d),
        paste0(block, sub, c(".self_attention.q.weight", ".self_attention.k.weight",
                             ".self_attention.v.weight", ".self_attention.o.weight",
                             ".layer_norm.weight"))
      )
    }
    shapes <- c(shapes, attention(0L), attention(1L), stats::setNames(
      list(d, c(ff, d), c(d, ff)),
      paste0(block, c("2.layer_norm.weight", "2.mlp.wi.weight", "2.mlp.wo.weight"))
    ))
  }
  shapes
}

# Random weights in the layout zulm::zl_safetensors_read() returns: a 1-d
# tensor is a plain vector, and a tensor of shape c(out, in) is the array
# c(in, out). The norm weights are 1 plus noise, as trained ones are near 1.
chronos2_synthetic_weights <- function(config = chronos2_synthetic_config(),
                                       seed = 20261225L, sd = 0.2) {
  shapes <- chronos2_synthetic_shapes(config)
  withr::with_seed(seed, Map(function(name, shape) {
    values <- stats::rnorm(prod(shape), sd = sd)
    if (grepl("norm", name, fixed = TRUE)) values <- values + 1
    if (length(shape) == 1L) values else array(values, rev(shape))
  }, names(shapes), shapes))
}

chronos2_synthetic_model <- function(config = chronos2_synthetic_config(),
                                     weights = chronos2_synthetic_weights(config)) {
  testthat::with_mocked_bindings(
    chronos2_constructor(config, weights),
    validate_chronos2_config = function(config) invisible(config)
  )
}

# The intermittent series of #52, on which both checkpoints' heads cross.
chronos2_intermittent_history <- function() {
  data.frame(
    t = 1:26,
    y = c(0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0)
  )
}
