# Forecast from a composed tidyverts foundation model

The
[`generics::forecast()`](https://generics.r-lib.org/reference/forecast.html)
method for a
[`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) fit.
Returns a `distributional` vector of predictive quantiles, one element
per row of `new_data`, which is what `fabletools` assembles into a
fable.

## Usage

``` r
# S3 method for class 'model_tsfm'
forecast(object, new_data, specials = NULL, ...)
```

## Arguments

- object:

  A fitted `model_tsfm`.

- new_data:

  Future rows supplied by `fabletools`.

- specials:

  Unused; supplied by `fabletools`.

- ...:

  Unused.

## Value

A `distributional` vector.

## Examples

``` r
history <- tsibble::tsibble(time = 1:24, value = cumsum(1:24), index = time)
fits <- fabletools::model(history, zutsfm = TSFM(value, model_id = "stub"))

# fabletools calls this method one key at a time; it returns the predictive
# distributions it then assembles into a fable.
fabletools::forecast(fits, h = 3)
#> # A fable: 3 x 4 [1]
#> # Key:     .model [1]
#>   .model  time       value .mean
#>   <chr>  <dbl>      <dist> <dbl>
#> 1 zutsfm    25 quantile[3]   300
#> 2 zutsfm    26 quantile[3]   300
#> 3 zutsfm    27 quantile[3]   300

zuk_unload("stub")
```
