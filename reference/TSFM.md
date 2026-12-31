# Compose a foundation model inside a tidyverts model definition

A
[`fabletools::new_model_definition()`](https://fabletools.tidyverts.org/reference/new-model-class.html)
wrapper so a pretrained checkpoint can be used inside
[`fabletools::model()`](https://fabletools.tidyverts.org/reference/model.html)
next to any other tidyverts model. The model is zero-shot: "training"
binds the observed history for a key, and
[`fabletools::forecast()`](https://generics.r-lib.org/reference/forecast.html)
runs the engine over it.

## Usage

``` r
TSFM(
  formula,
  model_id,
  revision = NULL,
  quantile_levels = NULL,
  device = NULL,
  ...
)
```

## Arguments

- formula:

  A model formula naming the response, for example `value`.

- model_id:

  Checkpoint id, as listed by
  [`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md).
  Use `"stub"` for the weight-free test fixture.

- revision:

  `NULL` for the catalogue's immutable revision, or that exact revision
  string.

- quantile_levels:

  Quantile levels to forecast; defaults to `c(0.1, 0.5, 0.9)`.

- device:

  Device requested for construction; see
  [`zuk_resolve_device()`](https://pedrobtz.github.io/zutsfm/reference/zuk_resolve_device.md).

- ...:

  Further load-affecting arguments passed to
  [`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md).

## Value

A `fabletools` model definition.

## Per key, not batched

fabletools evaluates one key at a time, so `TSFM()` runs the engine once
per series. The checkpoint itself is loaded once and reused from the
bounded resident cache (see
[`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md)
and
[`zuk_cache_status()`](https://pedrobtz.github.io/zutsfm/reference/zuk_cache_status.md)),
but the forward passes are not batched across series. For a wide panel,
prefer the batched route:

    forecast(model, panel, h = 12) |> fabletools::as_fable()

## What `.mean` holds

Every route carries the same predictive distribution, but they label the
point forecast differently. `fabletools` derives `.mean` from the
distribution, so a `TSFM()` fable reports the distribution's **mean**;
[`forecast.zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/forecast.zuk_model.md)
and
[`fabletools::as_fable()`](https://fabletools.tidyverts.org/reference/as-fable.html)
report the engine's exactly evaluated **median**. With few quantile
levels the two diverge on a skewed forecast.
[`median()`](https://rdrr.io/r/stats/median.html) of the distribution
recovers the engine's point forecast on any route:

    fc <- fabletools::forecast(fits, h = 12)
    median(fc$value)   # the engine's point forecast

## See also

[`forecast.zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/forecast.zuk_model.md)
for the batched panel route.

## Examples

``` r
history <- tsibble::tsibble(time = 1:12, value = cumsum(1:12), index = time)
fits <- fabletools::model(history, zutsfm = TSFM(value, model_id = "stub"))
fabletools::forecast(fits, h = 3)
#> # A fable: 3 x 4 [1]
#> # Key:     .model [1]
#>   .model  time       value .mean
#>   <chr>  <dbl>      <dist> <dbl>
#> 1 zutsfm    13 quantile[3]    78
#> 2 zutsfm    14 quantile[3]    78
#> 3 zutsfm    15 quantile[3]    78
zuk_unload("stub")
```
