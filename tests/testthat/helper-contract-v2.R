# Helpers for test-contract-v2.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

grouped_caps <- function(...) {
  new_zuk_capabilities("grouped", max_context = 512L, ...)
}

grouped_model <- function(caps = grouped_caps(multivariate = TRUE,
                                              past_covariates = TRUE,
                                              future_covariates = TRUE),
                          record = NULL) {
  new_zuk_model(
    architecture = "grouped", config = list(), capabilities = caps,
    predict_fn = function(context, h, quantile_levels) {
      matrix(context[length(context)], h, length(quantile_levels))
    },
    predict_batch_fn = function(contexts, horizons, quantile_levels, device, groups) {
      if (!is.null(record)) record(groups)
      lapply(which(groups$target), function(i) {
        matrix(contexts[[i]][length(contexts[[i]])], horizons[[i]],
               length(quantile_levels))
      })
    },
    contract_version = "1.1.0"
  )
}

three_series <- function() list(a = as.numeric(1:20), b = as.numeric(101:120),
                                c = as.numeric(201:220))
levels3 <- c(0.1, 0.5, 0.9)
