# What forecast() accepts as a panel. Each refusal here guards a request the
# engine used to answer silently with a forecast of the wrong history.

test_that("a tsibble with several key variables is refused, not merged", {
  skip_if_not_installed("tsibble")
  # Four series under two key variables. Taking only the first key used to
  # interleave (a, x) and (a, y) into one history and drop k2 from the output.
  panel <- tsibble::tsibble(
    k1 = rep(c("a", "b"), each = 20),
    k2 = rep(rep(c("x", "y"), each = 10), 2),
    t = rep(1:10, 4),
    y = as.numeric(c(1:10, 101:110, 201:210, 301:310)),
    key = c(k1, k2), index = t
  )
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  expect_error(forecast(model, panel, h = 2), class = "zuk_error_capability")
  expect_error(forecast(model, panel, h = 2, key = "k1"),
               class = "zuk_error_capability")
})

test_that("a single-key tsibble still forecasts each series on its own", {
  skip_if_not_installed("tsibble")
  panel <- tsibble::tsibble(
    k = rep(c("a", "b"), each = 10), t = rep(1:10, 2),
    y = as.numeric(c(1:10, 101:110)), key = k, index = t
  )
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  fc <- forecast(model, panel, h = 2)
  # The stub's point forecast is the last observed value of each series.
  expect_identical(fc$k, c("a", "a", "b", "b"))
  expect_equal(fc$.mean, c(10, 10, 110, 110))
})

test_that("duplicated (key, index) rows are refused for any input", {
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  panel <- data.frame(
    store = rep(c("a", "b"), each = 10), day = c(1:10, rep(1:5, each = 2)),
    sales = as.numeric(1:20)
  )
  expect_error(
    forecast(model, panel, h = 2, index = "day", key = "store", target = "sales"),
    class = "zuk_error_capability"
  )
  # No key: the whole frame is one series, so a repeated index is a duplicate.
  expect_error(
    forecast(model, data.frame(day = c(1:5, 5L), sales = as.numeric(1:6)),
             h = 2, index = "day", target = "sales"),
    class = "zuk_error_capability"
  )
  # The same rows with the duplicate removed are fine.
  fc <- forecast(model, data.frame(day = 1:5, sales = as.numeric(1:5)),
                 h = 2, index = "day", target = "sales")
  expect_identical(fc$day, 6:7)
})

test_that("a tsibble with implicit gaps is refused, pointing at fill_gaps()", {
  skip_if_not_installed("tsibble")
  full <- tsibble::tsibble(t = 1:30, y = as.numeric(1:30), index = t)
  gappy <- full[-(10:20), ]
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  expect_error(forecast(model, gappy, h = 2), class = "zuk_error_capability")
  # One gappy key refuses the panel: its history would compress time.
  panel <- tsibble::tsibble(
    k = rep(c("a", "b"), each = 10), t = c(1:10, 1:5, 7:11),
    y = as.numeric(1:20), key = k, index = t
  )
  expect_error(forecast(model, panel, h = 2), class = "zuk_error_capability")
  expect_identical(nrow(forecast(model, full, h = 2)), 2L)
})

test_that("the horizon must be one value", {
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  history <- data.frame(day = 1:20, sales = as.numeric(1:20))
  ask <- function(h) forecast(model, history, h = h, index = "day", target = "sales")
  expect_error(ask(c(3, 5)), class = "zuk_error_capability")
  expect_error(ask(NA), class = "zuk_error_capability")
  expect_error(ask(NA_real_), class = "zuk_error_capability")
  expect_error(ask(integer()), class = "zuk_error_capability")
  expect_error(ask("3"), class = "zuk_error_capability")
  expect_identical(nrow(ask(3)), 3L)
})
