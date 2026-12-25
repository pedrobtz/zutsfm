# Helpers for test-batching.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

# A contract-1.0 architecture that records the contexts the engine hands it,
# so a test can assert on what reached the forward pass rather than on a
# forecast that might not show the difference. It answers with the last value
# at every level, or with whatever `answer` returns.
recording_model <- function(record, max_context = 10L, answer = NULL) {
  new_zuk_model(
    architecture = "recorder",
    config = list(),
    capabilities = new_zuk_capabilities("recorder", max_context = max_context),
    predict_fn = function(context, h, quantile_levels) {
      matrix(context[length(context)], h, length(quantile_levels))
    },
    predict_batch_fn = function(contexts, horizons, quantile_levels, device) {
      record(contexts)
      if (!is.null(answer)) return(answer(contexts, horizons, quantile_levels))
      lapply(seq_along(contexts), function(i) {
        matrix(contexts[[i]][length(contexts[[i]])], horizons[[i]],
               length(quantile_levels))
      })
    }
  )
}
