# Report the capabilities of a model

Report the capabilities of a model

## Usage

``` r
zuk_capabilities(x, ...)
```

## Arguments

- x:

  A `zuk_model` (or another object carrying capability metadata).

- ...:

  Unused, for future methods.

## Value

A
[`new_zuk_capabilities()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_capabilities.md)
object.

## Examples

``` r
model <- zuk_pretrained("stub")
zuk_capabilities(model)
#> <zuk_capabilities>
#>   architecture:      stub
#>   max_context:       512        max_horizon: Inf
#>   quantiles:         native        levels: arbitrary
#>   multivariate:      FALSE        samples:   FALSE
#>   past_covariates:   FALSE        future_covariates: FALSE
#>   static_covariates: FALSE        fine_tunable: FALSE
#>   license:           MIT
#> 

zuk_capabilities(model)$max_context
#> [1] 512
zuk_unload("stub")
```
