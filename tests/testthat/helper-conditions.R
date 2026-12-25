# Helpers for test-conditions.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

capture_zuk_error <- function(expr) {
  tryCatch(force(expr), zuk_error = identity)
}

expect_one_policy_parent <- function(error) {
  policies <- c(
    "zuk_error_recoverable",
    "zuk_error_external",
    "zuk_error_internal"
  )
  expect_identical(
    sum(vapply(policies, function(policy) inherits(error, policy), logical(1))),
    1L
  )
  expect_s3_class(error, "zuk_error")
}
