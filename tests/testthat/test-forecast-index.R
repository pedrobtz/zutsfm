# The future index must come back in the observed index's own type. Extending
# in numeric space silently returned bare numbers for every tsibble calendar
# type, which breaks the join back to the caller's data and the interval a
# tsibble reports.

test_that("a numeric or integer index keeps its type", {
  numeric_out <- forecast_index(as.numeric(1:36))
  expect_type(numeric_out, "double")
  expect_equal(numeric_out, c(37, 38, 39))

  integer_out <- forecast_index(1:36)
  expect_type(integer_out, "integer")
  expect_identical(integer_out, 37:39)
})

test_that("a Date index keeps its class and its observed spacing", {
  daily <- forecast_index(seq(as.Date("2020-01-01"), by = "day", length.out = 36))
  expect_s3_class(daily, "Date")
  expect_equal(daily, as.Date(c("2020-02-06", "2020-02-07", "2020-02-08")))

  weekly <- forecast_index(seq(as.Date("2020-01-06"), by = "week", length.out = 36))
  expect_s3_class(weekly, "Date")
  expect_identical(as.numeric(diff(weekly)), c(7, 7))
})

test_that("a Date index of whole months is extended by calendar months", {
  # A median step in days put a monthly series ending 2022-12-01 at 03-04 and
  # 04-04 after two steps, so the forecast no longer joined its actuals.
  monthly <- forecast_index(
    seq(as.Date("2020-01-01"), by = "month", length.out = 36), h = 4L
  )
  expect_s3_class(monthly, "Date")
  expect_equal(monthly, as.Date(c("2023-01-01", "2023-02-01", "2023-03-01", "2023-04-01")))

  mid_month <- forecast_index(
    seq(as.Date("2019-06-15"), by = "month", length.out = 25), h = 2L
  )
  expect_equal(mid_month, as.Date(c("2021-07-15", "2021-08-15")))

  quarterly <- forecast_index(
    seq(as.Date("2020-02-10"), by = "quarter", length.out = 12)
  )
  expect_equal(quarterly, as.Date(c("2023-02-10", "2023-05-10", "2023-08-10")))

  yearly <- forecast_index(
    seq(as.Date("2004-03-01"), by = "year", length.out = 20)
  )
  # 365 days after 2023-03-01 is 2024-02-29.
  expect_equal(yearly, as.Date(c("2024-03-01", "2025-03-01", "2026-03-01")))
})

test_that("a Date index of month ends is extended to month ends", {
  # seq.Date() from the 31st overflows a short month (31 Jan + 1 month is
  # 2 March), so month ends are walked as month ends instead.
  ends <- seq(as.Date("2020-02-01"), by = "month", length.out = 24) - 1
  expect_equal(
    forecast_index(ends, h = 4L),
    as.Date(c("2022-01-31", "2022-02-28", "2022-03-31", "2022-04-30"))
  )
  quarter_ends <- seq(as.Date("2020-04-01"), by = "quarter", length.out = 8) - 1
  expect_equal(
    forecast_index(quarter_ends, h = 2L),
    as.Date(c("2022-03-31", "2022-06-30"))
  )
})

test_that("a whole-month step that lands on a missing day is refused", {
  # The 30th of every second month, ending in December: the next step would be
  # 30 February. Refused rather than rolled into March.
  idx <- as.Date(c("2020-06-30", "2020-08-30", "2020-10-30", "2020-12-30"))
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)
  expect_error(
    forecast(model, panel_with_index(idx), h = 2L, index = "when",
             key = "store", target = "sales"),
    class = "zuk_error_capability"
  )
})

test_that("a POSIXct index keeps its class and time zone", {
  hourly <- forecast_index(as.POSIXct("2020-01-01", tz = "UTC") + (0:35) * 3600)
  expect_s3_class(hourly, "POSIXct")
  expect_identical(attr(hourly, "tzone"), "UTC")
  # Storage type is seq()'s business; the instants are what matter.
  expect_equal(
    hourly,
    as.POSIXct("2020-01-02 12:00:00", tz = "UTC") + (0:2) * 3600
  )
})

test_that("tsibble calendar indexes are extended in their own periods", {
  skip_if_not_installed("tsibble")

  months <- forecast_index(
    tsibble::yearmonth(seq(as.Date("2020-01-01"), by = "month", length.out = 36))
  )
  expect_s3_class(months, "yearmonth")
  expect_identical(months, tsibble::yearmonth(c("2023 Jan", "2023 Feb", "2023 Mar")))

  quarters <- forecast_index(
    tsibble::yearquarter(seq(as.Date("2020-01-01"), by = "quarter", length.out = 36))
  )
  expect_s3_class(quarters, "yearquarter")
  expect_identical(quarters[[1]], tsibble::yearquarter("2029 Q1"))

  weeks <- forecast_index(
    tsibble::yearweek(seq(as.Date("2020-01-06"), by = "week", length.out = 36))
  )
  expect_s3_class(weeks, "yearweek")
  expect_identical(as.numeric(diff(as.Date(weeks))), c(7, 7))
})

test_that("a fable built from a calendar index reports the right interval", {
  skip_if_not_installed("tsibble")
  skip_if_not_installed("fabletools")

  history <- tsibble::tsibble(
    when  = tsibble::yearmonth(seq(as.Date("2020-01-01"), by = "month", length.out = 36)),
    store = "a",
    sales = as.numeric(1:36),
    index = when, key = store
  )
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)

  fable <- fabletools::as_fable(forecast(model, history, h = 3))
  expect_s3_class(fable[["when"]], "yearmonth")
  expect_identical(format(tsibble::interval(fable)), "1M")
})

test_that("an index type that cannot be extended is refused, not downgraded", {
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)

  character_index <- data.frame(
    when  = letters[1:10],
    sales = as.numeric(1:10)
  )
  expect_error(
    forecast(model, character_index, h = 2, index = "when", target = "sales"),
    class = "zuk_error_capability"
  )
})
