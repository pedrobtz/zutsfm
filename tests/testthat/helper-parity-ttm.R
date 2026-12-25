# Helpers for test-parity-ttm.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

parity_fixture_dir <- function() {
  testthat::test_path("fixtures", "ttm")
}

read_parity_fixtures <- function(dir) {
  files <- list.files(dir, pattern = "\\.json$", full.names = TRUE)
  lapply(files, function(f) jsonlite::fromJSON(f, simplifyVector = TRUE))
}
