# Fit (bind) a foundation model to training history

Fit (bind) a foundation model to training history

## Usage

``` r
zuk_fit(x, ...)

# S3 method for class 'formula'
zuk_fit(
  x,
  data,
  model,
  index,
  id = NULL,
  quantile_levels = c(0.1, 0.5, 0.9),
  ...
)

# S3 method for class 'data.frame'
zuk_fit(
  x,
  model,
  target,
  index,
  id = NULL,
  quantile_levels = c(0.1, 0.5, 0.9),
  ...
)
```

## Arguments

- x:

  A `formula` or a `data.frame`.

- ...:

  Passed to methods.

- data:

  Training data: one row per (series, time) with the target, a time
  `index` column, and an optional series `id` column.

- model:

  A `zuk_model` from
  [`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md).

- index, id:

  Column names of the time index and (optional) series id.

- quantile_levels:

  Numeric vector of quantile levels to forecast.

- target:

  Column name of the target series (data.frame method).

## Value

A `zuk_fit` object.

## Examples

``` r
model <- zuk_pretrained("stub")
train <- data.frame(
  store = rep(c("a", "b"), each = 40),
  day   = rep(1:40, 2),
  sales = c(cumsum(rep(2, 40)) + 100, cumsum(rep(1, 40)) + 50)
)

# Formula interface: the left-hand side names the target series.
fit <- zuk_fit(sales ~ ., data = train, model = model,
                index = "day", id = "store")
fit
#> <zuk_fit> ("stub")
#> target "sales" over 2 series

# Or name the columns directly.
zuk_fit(train, model = model, target = "sales", index = "day", id = "store")
#> <zuk_fit> ("stub")
#> target "sales" over 2 series

zuk_unload("stub")
```
