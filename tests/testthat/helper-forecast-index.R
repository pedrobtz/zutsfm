# Helpers for test-forecast-index.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

panel_with_index <- function(idx) {
  data.frame(
    store = "a",
    when  = idx,
    sales = as.numeric(seq_along(idx)) + sin(seq_along(idx))
  )
}

forecast_index <- function(idx, h = 3L) {
  fc <- forecast(
    zuk_pretrained("stub"), panel_with_index(idx), h = h,
    index = "when", key = "store", target = "sales"
  )
  on.exit(zuk_unload("stub"), add = TRUE)
  fc[["when"]]
}
