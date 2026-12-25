# Helpers for test-conformance.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

# A conforming baseline the negative cases mutate.
conforming_arch <- function(max_context = 128L,
                            predict_fn = NULL,
                            predict_batch_fn = NULL,
                            # 1.0.0, not zuk_contract_version(): that is the
                            # *engine's* version, and this baseline's batch
                            # function takes four arguments, so claiming 1.1
                            # would advertise a signature it does not have.
                            contract_version = "1.0.0") {
  predict_fn <- predict_fn %||% function(context, h, quantile_levels) {
    if (length(context) == 0L) stop("empty context")
    last <- context[length(context)]
    outer(rep(last, h), stats::qnorm(quantile_levels), `+`)
  }
  function(config, weights) {
    new_zuk_model(
      architecture     = "conforming",
      config           = config,
      capabilities     = new_zuk_capabilities("conforming", max_context = max_context),
      predict_fn       = predict_fn,
      predict_batch_fn = predict_batch_fn,
      contract_version = contract_version
    )
  }
}

# Run the harness in reporting mode. `error = FALSE` warns by design, which is
# right for a user at the console but noise in a suite, so swallow it here --- the
# warn-vs-abort behaviour itself is asserted in its own test at the bottom.
check_report <- function(constructor, ...) {
  suppressWarnings(zuk_check_architecture(constructor, ..., error = FALSE))
}

# Names of the checks that failed, for terse assertions below.
failures <- function(report) {
  report$name[!is.na(report$ok) & !report$ok]
}
