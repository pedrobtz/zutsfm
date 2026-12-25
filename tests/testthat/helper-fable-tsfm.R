# Helpers for test-fable-tsfm.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

skip_if_no_fable <- function() {
  skip_if_not_installed("fabletools")
  skip_if_not_installed("tsibble")
}

fable_panel <- function(n = 24L, keys = c("a", "b")) {
  set.seed(20260813L)
  rows <- lapply(keys, function(k) {
    data.frame(
      t = seq_len(n),
      v = as.numeric(100 + cumsum(stats::rnorm(n))),
      g = k,
      stringsAsFactors = FALSE
    )
  })
  tsibble::as_tsibble(do.call(rbind, rows), key = "g", index = "t")
}
