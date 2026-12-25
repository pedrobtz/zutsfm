# Portions derived from Chronos-2, Copyright Amazon.com, Inc. or its affiliates.
# Translated and modified for R by the zutsfm authors.
# Licensed under Apache-2.0; see inst/COPYRIGHTS and
# inst/LICENSES/Apache-2.0.txt.

# Checkpoint-to-store tensor mapping for the pinned Chronos-2 checkpoint.
#
# Upstream nests each block's two attention sublayers under `layer.0` and
# `layer.1`, with the feed-forward at `layer.2`; the zulm store
# (R/chronos2-zulm.R) names them for what they attend over. The map is
# explicit so an unsupported checkpoint variant is diagnosable before any
# tensor is assigned.

chronos2_weight_map <- function(config) {
  map <- c(
    "input_patch_embedding.hidden_layer.weight"    = "input_embedding.hidden",
    "input_patch_embedding.hidden_layer.bias"      = "input_embedding.hidden_bias",
    "input_patch_embedding.output_layer.weight"    = "input_embedding.out",
    "input_patch_embedding.output_layer.bias"      = "input_embedding.out_bias",
    "input_patch_embedding.residual_layer.weight"  = "input_embedding.skip",
    "input_patch_embedding.residual_layer.bias"    = "input_embedding.skip_bias",
    "output_patch_embedding.hidden_layer.weight"   = "output_embedding.hidden",
    "output_patch_embedding.hidden_layer.bias"     = "output_embedding.hidden_bias",
    "output_patch_embedding.output_layer.weight"   = "output_embedding.out",
    "output_patch_embedding.output_layer.bias"     = "output_embedding.out_bias",
    "output_patch_embedding.residual_layer.weight" = "output_embedding.skip",
    "output_patch_embedding.residual_layer.bias"   = "output_embedding.skip_bias",
    "shared.weight"                                = "shared",
    "encoder.final_layer_norm.weight"              = "final_norm"
  )
  for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
    src <- sprintf("encoder.block.%d", idx)
    dst <- sprintf("blocks.%d", idx)
    map <- c(map, stats::setNames(
      c(
        paste0(dst, ".time_attn.", c("q", "k", "v", "o")),
        paste0(dst, ".time_norm"),
        paste0(dst, ".group_attn.", c("q", "k", "v", "o")),
        paste0(dst, ".group_norm"),
        paste0(dst, c(".ff_norm", ".wi", ".wo"))
      ),
      c(
        paste0(src, ".layer.0.self_attention.", c("q", "k", "v", "o"), ".weight"),
        paste0(src, ".layer.0.layer_norm.weight"),
        paste0(src, ".layer.1.self_attention.", c("q", "k", "v", "o"), ".weight"),
        paste0(src, ".layer.1.layer_norm.weight"),
        paste0(src, c(".layer.2.layer_norm.weight", ".layer.2.mlp.wi.weight",
                      ".layer.2.mlp.wo.weight"))
      )
    ))
  }
  map
}

# The shape of every tensor in chronos2_weight_map(), as the checkpoint
# stores it: row-major, so a linear weight is [out, in]. Derived from the
# validated configuration, so a tensor of the wrong shape is refused when the
# store is built rather than when a graph first multiplies it.
chronos2_expected_state_spec <- function(config) {
  d <- as.integer(config$d_model)
  ff <- as.integer(config$d_ff)
  inner <- as.integer(config$num_heads) * as.integer(config$d_kv)
  inputs <- 3L * as.integer(config$input_patch_size)
  outputs <- as.integer(config$output_patch_size) * length(config$quantiles)
  embedding <- function(prefix, n_in, n_out) {
    stats::setNames(
      list(c(ff, n_in), ff, c(n_out, ff), n_out, c(n_out, n_in), n_out),
      paste0(prefix, ".", rep(c("hidden_layer", "output_layer", "residual_layer"),
                              each = 2L), c(".weight", ".bias"))
    )
  }
  spec <- c(
    embedding("input_patch_embedding", inputs, d),
    embedding("output_patch_embedding", d, outputs),
    list("shared.weight" = c(as.integer(config$vocab_size %||% 2L), d),
         "encoder.final_layer_norm.weight" = d)
  )
  for (idx in seq_len(as.integer(config$num_layers)) - 1L) {
    src <- sprintf("encoder.block.%d", idx)
    attention <- stats::setNames(
      list(c(inner, d), c(inner, d), c(inner, d), c(d, inner)),
      paste0(".self_attention.", c("q", "k", "v", "o"), ".weight")
    )
    spec <- c(
      spec,
      stats::setNames(attention, paste0(src, ".layer.0", names(attention))),
      stats::setNames(list(d), paste0(src, ".layer.0.layer_norm.weight")),
      stats::setNames(attention, paste0(src, ".layer.1", names(attention))),
      stats::setNames(list(d), paste0(src, ".layer.1.layer_norm.weight")),
      stats::setNames(list(d, c(ff, d), c(d, ff)),
                      paste0(src, c(".layer.2.layer_norm.weight", ".layer.2.mlp.wi.weight",
                                    ".layer.2.mlp.wo.weight")))
    )
  }
  spec
}
