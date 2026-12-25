# Helpers for test-timesfm-reference.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

timesfm_reference_files <- function() {
  list.files(
    testthat::test_path("fixtures", "timesfm"),
    pattern = "\\.json$",
    full.names = TRUE
  )
}
