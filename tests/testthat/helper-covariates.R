# Helpers for test-covariates.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

grouped_capabilities <- function(architecture = "stub", ...) {
  new_zuk_capabilities(architecture, max_context = 512L, ...)
}

# Records what the engine hands the architecture, so a test can assert on the
# request rather than only on the shape of the answer.
recording_arch <- function(record, caps = grouped_capabilities(
    past_covariates = TRUE, future_covariates = TRUE)) {
  function(config, weights) {
    new_zuk_model(
      "stub", config, caps,
      predict_fn = function(context, h, quantile_levels) {
        matrix(context[length(context)], h, length(quantile_levels))
      },
      predict_batch_fn = function(contexts, horizons, quantile_levels, device, groups) {
        record(list(groups = groups, contexts = contexts))
        lapply(which(groups$target), function(i) {
          matrix(contexts[[i]][length(contexts[[i]])], horizons[[i]],
                 length(quantile_levels))
        })
      },
      contract_version = "1.1.0"
    )
  }
}

local_grouped_stub <- function(record, ..., env = parent.frame()) {
  zuk_register_arch("stub", recording_arch(record, ...), overwrite = TRUE)
  withr::defer(zuk_register_arch("stub", stub_constructor, overwrite = TRUE), envir = env)
}

sales_panel <- function() {
  data.frame(
    store   = rep(c("a", "b"), each = 30),
    region  = "north",
    day     = rep(1:30, 2),
    sales   = c(cumsum(rep(2, 30)) + 100, cumsum(rep(1, 30)) + 50),
    promo   = rep(c(0, 1), 30),
    traffic = as.numeric(rep(seq_len(30), 2))
  )
}
