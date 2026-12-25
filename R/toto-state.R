# Portions derived from Toto 2.0, Copyright 2026 Datadog, Inc.
# Translated and modified for R by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Checkpoint-to-store tensor mapping for the pinned Toto 2.0 4M checkpoint.
#
# The zulm store (R/toto-zulm.R) uses flat parameter names where the reference
# nests a module per projection, so the map is explicit rather than an
# identity. Keeping it explicit is what makes an unsupported checkpoint variant
# diagnosable before any tensor is assigned.

toto_weight_map <- function(config) {
  layers <- as.integer(config$num_layers)
  map <- c(
    "patch_proj.linear1.weight"   = "patch_proj.linear1",
    "patch_proj.linear1.bias"     = "patch_proj.linear1_bias",
    "patch_proj.linear2.weight"   = "patch_proj.linear2",
    "patch_proj.linear2.bias"     = "patch_proj.linear2_bias",
    "patch_proj.skip_proj.weight" = "patch_proj.skip",
    "patch_proj.skip_proj.bias"   = "patch_proj.skip_bias"
  )
  for (idx in seq_len(layers) - 1L) {
    src <- sprintf("transformer.layers.%d", idx)
    dst <- sprintf("layers.%d", idx)
    map <- c(map, stats::setNames(
      paste0(dst, c(
        ".attn.in_proj", ".attn.in_proj_bias", ".attn.out_proj",
        ".attn.out_proj_bias", ".attn.per_dim_scale",
        ".attn_tau", ".mlp_tau", ".ff1", ".ff2"
      )),
      paste0(src, c(
        ".attn.in_proj.weight", ".attn.in_proj.bias", ".attn.out_proj.weight",
        ".attn.out_proj.bias", ".attn._pds.per_dim_scale",
        ".attn_tau", ".mlp_tau", ".ffn.fc1.weight", ".ffn.fc2.weight"
      ))
    ))
  }
  head <- "output_head.param_projection.proj"
  c(map, stats::setNames(
    paste0("output_head.", c("linear1", "linear1_bias", "linear2",
                             "linear2_bias", "skip", "skip_bias")),
    paste0(head, c(".linear1.weight", ".linear1.bias", ".linear2.weight",
                   ".linear2.bias", ".skip_proj.weight", ".skip_proj.bias"))
  ))
}

# Each tensor's shape, as the checkpoint stores it: row-major, so a linear
# weight is [out, in], and the two residual gains per layer are 0-d scalars,
# integer(). Derived from the validated configuration, in the order of
# toto_weight_map(); toto_zulm_store() checks every tensor against it before
# it declares a parameter (#50).
toto_expected_state_spec <- function(config) {
  d <- as.integer(config$d_model)
  patch <- as.integer(config$patch_size)
  heads <- as.integer(config$num_heads)
  qk <- heads * as.integer(config$qk_dim)
  v <- heads * as.integer(config$v_dim)
  ff <- as.integer(config$d_ff)
  quantiles <- length(config$quantiles)
  # The patch embedding and the output head are residual MLPs whose hidden
  # width is fixed at four times the model width; the config does not
  # record it.
  hidden <- 4L * d
  mlp <- function(prefix, n_in, n_out) {
    stats::setNames(
      list(c(hidden, n_in), hidden, c(n_out, hidden), n_out, c(n_out, n_in), n_out),
      paste0(prefix, c(".linear1.weight", ".linear1.bias", ".linear2.weight",
                       ".linear2.bias", ".skip_proj.weight", ".skip_proj.bias"))
    )
  }
  # The patch embedding reads each value and its unobserved flag.
  spec <- mlp("patch_proj", 2L * patch, d)
  for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
    layer <- stats::setNames(
      list(c(2L * qk + v, d), 2L * qk + v, c(d, v), d, as.integer(config$qk_dim),
           integer(), integer(), c(2L * ff, d), c(d, ff)),
      paste0(sprintf("transformer.layers.%d", idx), c(
        ".attn.in_proj.weight", ".attn.in_proj.bias", ".attn.out_proj.weight",
        ".attn.out_proj.bias", ".attn._pds.per_dim_scale", ".attn_tau",
        ".mlp_tau", ".ffn.fc1.weight", ".ffn.fc2.weight"
      ))
    )
    spec <- c(spec, layer)
  }
  # The head emits every trained quantile for each value of the next patch.
  c(spec, mlp("output_head.param_projection.proj", d, patch * quantiles))
}

# The u-muP primitives that R/toto-zulm.R composes follow the reference's
# `dd_unit_scaling`: those factors apply at inference, not just training, and
# nothing in the state dict hints at them, so a port that treats `uu.Linear`
# as a plain linear layer maps all 48 tensors and computes the wrong answer.

# One group of `layer_group_size` layers holds `num_variate_layers_per_group`
# variate layers, placed last unless `variate_layer_first`.
toto_is_variate_layer <- function(layer_idx, config) {
  group <- as.integer(config$layer_group_size)
  variate <- as.integer(config$num_variate_layers_per_group)
  if (isTRUE(config$variate_layer_first)) {
    layer_idx %% group < variate
  } else {
    layer_idx %% group >= group - variate
  }
}

toto_round_up <- function(value, multiple) {
  as.integer(ceiling(value / multiple) * multiple)
}
