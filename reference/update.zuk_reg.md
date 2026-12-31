# Update a zutsfm model specification

The [`stats::update()`](https://rdrr.io/r/stats/update.html) method
every `parsnip` specification is expected to provide. `tune` reaches it
through
[`tune::finalize_workflow()`](https://tune.tidymodels.org/reference/finalize_model.html)
when it substitutes a chosen `context_length` back into the spec, so
without it the whole tuning path fails with
[`update.default()`](https://rdrr.io/r/stats/update.html)'s "need an
object with call component".

## Usage

``` r
# S3 method for class 'zuk_reg'
update(object, parameters = NULL, context_length = NULL, fresh = FALSE, ...)
```

## Arguments

- object:

  A
  [`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md)
  specification.

- parameters:

  A one-row tibble or named list of parameter values, as supplied by
  [`tune::finalize_workflow()`](https://tune.tidymodels.org/reference/finalize_model.html).

- context_length:

  New context length, or `NULL` to leave it unchanged.

- fresh:

  If `TRUE`, replace the argument set rather than modifying it.

- ...:

  Not used.

## Value

An updated
[`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md)
specification.

## Examples

``` r
spec <- zuk_reg(context_length = 512L)
update(spec, context_length = 128L)
#> zuk reg Model Specification (regression)
#> 
#> Main Arguments:
#>   context_length = 128
#> 
#> Computational engine: zutsfm 
#> 
```
