# Toto at its real dimensions, with random weights instead of trained ones.
#
# Unlike the TimesFM helper this is *not* reduced, and cannot be:
# `toto_constructor()` validates every dimension against the pinned
# configuration, so a smaller variant is refused before construction. Going
# around it would buy a smaller model at the cost of testing the constructor,
# which is a worse trade -- and it would buy little, since construction takes
# 0.2s and the whole file runs in about the same time as the reduced TimesFM
# one.
#
# The point is that no checkpoint is downloaded. The structural invariants ---
# batch/loop agreement, determinism, monotone quantiles, the unobserved-patch
# masking --- hold for any weights, so they run on every platform rather than
# only where the 16 MB checkpoint is cached. Nothing here needs `torch`.
toto_synthetic_config <- function() {
  list(
    architecture = "toto2",
    model_id = "synthetic/toto",
    revision = strrep("c", 40L),
    device = "cpu",
    d_model = 256L,
    d_ff = 688L,
    num_heads = 4L,
    num_layers = 4L,
    qk_dim = 64L,
    v_dim = 64L,
    patch_size = 32L,
    num_output_patches = 1L,
    layer_group_size = 4L,
    num_variate_layers_per_group = 1L,
    variate_layer_first = FALSE,
    norm_eps = 1e-4,
    attn_bias = TRUE,
    mlp_bias = FALSE,
    qk_norm = FALSE,
    norm_include_weight = FALSE,
    pre_norm = TRUE,
    per_dim_scale = TRUE,
    use_xpos = TRUE,
    residual_mult = 0.75,
    residual_attn_ratio = sqrt(128 / log(128)),
    quantiles = seq(0.1, 0.9, by = 0.1)
  )
}

# The checkpoint's tensor shapes, row-major [out, in] as the safetensors
# header records them, in the order of toto_weight_map(). Derived from the
# configuration rather than from a module, so no tensor runtime is needed;
# toto_zulm_store() refuses a missing or extra name, and a wrong shape fails
# in the graph.
toto_synthetic_shapes <- function(config = toto_synthetic_config()) {
  d <- as.integer(config$d_model)
  hidden <- 4L * d
  inputs <- 2L * as.integer(config$patch_size)
  outputs <- as.integer(config$patch_size) * length(config$quantiles)
  heads <- as.integer(config$num_heads)
  qkv <- heads * (2L * as.integer(config$qk_dim) + as.integer(config$v_dim))
  ff <- as.integer(config$d_ff)
  mlp <- function(prefix, n_in, n_out) {
    stats::setNames(
      list(c(hidden, n_in), hidden, c(n_out, hidden), n_out, c(n_out, n_in), n_out),
      paste0(prefix, c(".linear1.weight", ".linear1.bias", ".linear2.weight",
                       ".linear2.bias", ".skip_proj.weight", ".skip_proj.bias"))
    )
  }
  shapes <- mlp("patch_proj", inputs, d)
  for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
    l <- sprintf("transformer.layers.%d", idx)
    shapes <- c(shapes, stats::setNames(
      list(c(qkv, d), qkv, c(d, heads * as.integer(config$v_dim)), d,
           as.integer(config$qk_dim), integer(), integer(), c(2L * ff, d), c(d, ff)),
      paste0(l, c(".attn.in_proj.weight", ".attn.in_proj.bias",
                  ".attn.out_proj.weight", ".attn.out_proj.bias",
                  ".attn._pds.per_dim_scale", ".attn_tau", ".mlp_tau",
                  ".ffn.fc1.weight", ".ffn.fc2.weight"))
    ))
  }
  c(shapes, mlp("output_head.param_projection.proj", d, outputs))
}

# Random weights as R arrays in the layout zulm::zl_safetensors_read()
# returns: a tensor of shape c(out, in) is the array c(in, out). The two
# residual gains per layer are 0-dimension scalars, fixed at 0.5. `sd` is the
# weights' scale. The default keeps the forecast close to the scaler's
# location, which the structural tests want; the cross-runtime fixture uses 1,
# the scale u-muP trains at, so that the network moves the forecast.
toto_synthetic_weights <- function(config = toto_synthetic_config(),
                                   seed = 20260904L, sd = 0.05) {
  shapes <- toto_synthetic_shapes(config)
  withr::with_seed(seed, lapply(shapes, function(shape) {
    if (!length(shape)) return(0.5)
    values <- stats::rnorm(prod(shape), sd = sd)
    if (length(shape) == 1L) values else array(values, rev(shape))
  }))
}

toto_synthetic_model <- function(config = toto_synthetic_config()) {
  toto_constructor(config, toto_synthetic_weights(config))
}

# A frozen reference on synthetic weights; see fixtures/README.md.
read_toto_synthetic_fixture <- function(name) {
  jsonlite::read_json(
    test_path("fixtures", "toto", "synthetic", paste0(name, ".json")),
    simplifyVector = FALSE
  )
}

# Every binding named `name` that a handle's closures can still reach: the
# environments of its predict functions and their parents, up to the
# package namespace.
closure_bindings <- function(model, name) {
  found <- list()
  for (fn in list(model$predict_fn, model$predict_batch_fn)) {
    env <- environment(fn)
    while (!identical(env, asNamespace("zutsfm")) && !identical(env, emptyenv()) &&
           !identical(env, globalenv())) {
      if (exists(name, envir = env, inherits = FALSE)) {
        found[[length(found) + 1L]] <- get(name, envir = env, inherits = FALSE)
      }
      env <- parent.env(env)
    }
  }
  found
}

# Each pinned Toto config field, with values that must each be refused on
# their own (#67, #71). A field whose default is the pinned value is also
# perturbed to something else, never removed.
toto_config_perturbations <- function() {
  list(
    list("d_model", 128L), list("d_ff", 512L), list("num_heads", 8L),
    list("num_layers", 8L), list("qk_dim", 32L), list("v_dim", 32L),
    list("patch_size", 16L), list("num_output_patches", 2L),
    list("layer_group_size", 2L), list("num_variate_layers_per_group", 2L),
    list("d_model", 256.5), list("d_model", "256"),
    list("residual_attn_ratio", 4), list("residual_attn_ratio", "5.1"),
    list("norm_eps", 0.5), list("norm_eps", 1e-5), list("norm_eps", 0),
    list("norm_eps", -1e-4), list("norm_eps", "1e-4"), list("norm_eps", c(1e-4, 1e-4)),
    list("quantiles", c(0.1, 0.5, 0.9)), list("quantiles", seq(0.2, 1, by = 0.1)),
    list("use_xpos", FALSE), list("per_dim_scale", FALSE), list("pre_norm", FALSE),
    list("attn_bias", FALSE), list("mlp_bias", TRUE), list("qk_norm", TRUE),
    list("norm_include_weight", TRUE), list("variate_layer_first", TRUE)
  )
}
