# Convert a zutsfm forecast to a fable

A method for
[`fabletools::as_fable()`](https://fabletools.tidyverts.org/reference/as-fable.html),
so a `zuk_forecast` flows into
[`fabletools::accuracy()`](https://generics.r-lib.org/reference/accuracy.html),
reconciliation, and the tidyverts plotting stack.

## Usage

``` r
as_fable.zuk_forecast(x, ...)
```

## Arguments

- x:

  A `zuk_forecast`.

- ...:

  Unused.

## Value

A `fable` object.

## Details

fabletools is an optional adapter dependency, so this method is
registered lazily from `.onLoad()` via
[`vctrs::s3_register()`](https://vctrs.r-lib.org/reference/s3_register.html)
— it becomes available as soon as fabletools is loaded, and its absence
never blocks loading zutsfm. Call it as `fabletools::as_fable(x)`;
zutsfm deliberately does not define a competing `as_fable()` generic.

## Examples

``` r
model <- zuk_pretrained("stub")
history <- tsibble::tsibble(
  month = tsibble::yearmonth(seq(as.Date("2020-01-01"), by = "month",
                                 length.out = 36)),
  sales = as.numeric(1:36),
  index = month
)

# Call it qualified: zutsfm registers a method rather than a rival generic.
fabletools::as_fable(forecast(model, history, h = 3))
#> # A fable: 3 x 4 [1M]
#> # Key:     .series [1]
#>   .series    month .mean       sales
#>   <chr>      <mth> <dbl>      <dist>
#> 1 .series 2023 Jan    36 quantile[3]
#> 2 .series 2023 Feb    36 quantile[3]
#> 3 .series 2023 Mar    36 quantile[3]

zuk_unload("stub")
```
