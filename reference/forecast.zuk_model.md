# Forecast future values with a foundation model

The convenience surface: hand a panel of history and a horizon, get a
`zuk_forecast` back. This is a method for
[`generics::forecast()`](https://generics.r-lib.org/reference/forecast.html),
the same generic fabletools and modeltime dispatch on, so attaching
zutsfm alongside them never masks the verb.

## Usage

``` r
# S3 method for class 'zuk_model'
forecast(
  object,
  new_data,
  h = 1L,
  quantile_levels = c(0.1, 0.5, 0.9),
  index = NULL,
  key = NULL,
  target = NULL,
  covariates = NULL,
  future = NULL,
  group = NULL,
  batch_size = NULL,
  device = NULL,
  ...
)
```

## Arguments

- object:

  A `zuk_model`.

- new_data:

  A `tsibble` (index/key inferred) or a `data.frame`.

- h:

  Integer forecast horizon.

- quantile_levels:

  Numeric vector of quantile levels in `(0, 1)`.

- index, key, target:

  Column names; required for the `data.frame` method, inferred for a
  `tsibble`.

- covariates:

  Character vector naming columns of `new_data` to condition on. Named
  rather than inferred from the leftover columns, because an unspecified
  `target` is itself inferred from those. A covariate that also appears
  in `future` is future-known; one that does not is past-only.

- future:

  Data frame of future covariate values, carrying the `key` column and
  one column per future-known covariate, with `h` rows per series. If it
  also carries the `index` column, each series' rows are ordered by it
  and must be indexed exactly as the forecast is; without it, rows are
  read in order. Covariates, past and future, must be finite numbers.

- group:

  Optional column of `new_data` naming the task a series belongs to.
  `NULL` gives one task per series, which is the existing behaviour and
  keeps a forecast a function of its own series. Naming a column opts in
  to cross-series learning, where series sharing a task inform one
  another.

- batch_size, device:

  Passed to
  [`zuk_run_batches()`](https://pedrobtz.github.io/zutsfm/reference/zuk_run_batches.md).

- ...:

  Unused.

## Value

A `zuk_forecast`.

## Examples

``` r
model <- zuk_pretrained("stub")

# A plain data frame needs its index and target columns named.
history <- data.frame(day = 1:60, sales = cumsum(rep(2, 60)) + 100)
fc <- forecast(model, history, h = 5, index = "day", target = "sales")
fc
#> <zuk_forecast> of "sales"
#> 1 series x horizon, quantile levels 0.1, 0.5, and 0.9
#>   .series day .mean .distribution
#> 1 .series  61   220   quantile[3]
#> 2 .series  62   220   quantile[3]
#> 3 .series  63   220   quantile[3]
#> 4 .series  64   220   quantile[3]
#> 5 .series  65   220   quantile[3]

as.data.frame(fc)
#>   .series day .mean .distribution
#> 1 .series  61   220   quantile[3]
#> 2 .series  62   220   quantile[3]
#> 3 .series  63   220   quantile[3]
#> 4 .series  64   220   quantile[3]
#> 5 .series  65   220   quantile[3]

# A panel: one row per series and time step, keyed by `store`.
panel <- data.frame(
  store = rep(c("a", "b"), each = 60),
  day   = rep(1:60, 2),
  sales = c(cumsum(rep(2, 60)) + 100, cumsum(rep(1, 60)) + 50)
)
forecast(model, panel, h = 3, index = "day", key = "store", target = "sales")
#> <zuk_forecast> of "sales"
#> 2 series x horizon, quantile levels 0.1, 0.5, and 0.9
#>   store day .mean .distribution
#> 1     a  61   220   quantile[3]
#> 2     a  62   220   quantile[3]
#> 3     a  63   220   quantile[3]
#> 4     b  61   110   quantile[3]
#> 5     b  62   110   quantile[3]
#> 6     b  63   110   quantile[3]

zuk_unload("stub")
```
