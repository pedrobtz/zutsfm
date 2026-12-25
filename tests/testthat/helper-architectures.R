# Helpers for test-architectures.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

# The two pinned configurations, flattened as chronos2_constructor() does.
chronos2_pinned_config <- function(variant = c("base", "small")) {
  variant <- match.arg(variant)
  shape <- switch(variant,
    base = list(d_model = 768L, d_ff = 3072L, num_heads = 12L, num_layers = 12L,
                quantiles = c(0.01, seq(0.05, 0.95, by = 0.05), 0.99)),
    small = list(d_model = 512L, d_ff = 2048L, num_heads = 8L, num_layers = 6L,
                 quantiles = c(0.01, 0.05, seq(0.1, 0.9, by = 0.1), 0.95, 0.99))
  )
  c(shape, list(
    d_kv = 64L, input_patch_size = 16L, output_patch_size = 16L,
    input_patch_stride = 16L, context_length = 8192L, max_output_patches = 64L,
    dense_act_fn = "relu", is_gated_act = FALSE, use_arcsinh = TRUE,
    use_reg_token = TRUE, model_id = "test/chronos-2", revision = "abc"
  ))
}
