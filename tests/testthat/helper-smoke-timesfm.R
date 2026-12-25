# Helpers for test-smoke-timesfm.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

skip_unless_timesfm_checkpoint <- function() {
  skip_unless_checkpoint("timesfm")
  skip_if_no_torch()
  record <- zuk_catalogue_get("google/timesfm-2.5-200m-pytorch")
  skip_if_not(identical(record$state, "supported"), "TimesFM is not supported.")
  invisible(record)
}

smoke_panel <- function(n = 96L, keys = c("store_a", "store_b")) {
  set.seed(20260813L)
  rows <- lapply(keys, function(k) {
    data.frame(
      date = as.Date("2024-01-01") + seq_len(n) - 1L,
      sales = as.numeric(
        100 + seq_len(n) * 0.3 + 8 * sin(seq_len(n) * 2 * pi / 7) +
          stats::rnorm(n, sd = 1.5)
      ),
      store = k,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}
