# List curated time-series foundation-model checkpoints

Returns static checkpoint metadata without downloading configs, weights,
or constructing a model. Cache availability is checked using local-only
`hfhub` probes. The safe default lists only checkpoints that have passed
both architecture-conformance and numerical-parity gates; `state = NULL`
also includes experimental and scaffold records.

## Usage

``` r
zuk_models(state = "supported")
```

## Arguments

- state:

  One of `"supported"`, `"experimental"`, or `"scaffold"`; `NULL`
  returns every catalogue entry.

## Value

A data frame with one row per checkpoint. `quantile_levels` is a
list-column and `cached` is `TRUE`, `FALSE`, or `NA` when no manifest
has been defined.

## Examples

``` r
zuk_models()
#>                          model_id architecture
#> 1 google/timesfm-2.5-200m-pytorch      timesfm
#> 2                amazon/chronos-2     chronos2
#> 3       autogluon/chronos-2-small     chronos2
#> 4             Datadog/Toto-2.0-4m        toto2
#>                                   revision     state max_context
#> 1 1d952420fba87f3c6dee4f240de0f1a0fbc790e3 supported       16256
#> 2 29ec3766d36d6f73f0696f85560a422f50e8498c supported        8192
#> 3 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a supported        8192
#> 4 8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9 supported        4096
#>   quantile_levels multivariate past_covariates future_covariates  n_params
#> 1    0.1, 0.2....        FALSE           FALSE             FALSE 231289280
#> 2    0.01, 0.....         TRUE            TRUE              TRUE 119477664
#> 3    0.01, 0.....         TRUE            TRUE              TRUE  27934624
#> 4    0.1, 0.2....        FALSE           FALSE             FALSE   4144456
#>   size_bytes cached    license
#> 1  925181104  FALSE Apache-2.0
#> 2  477930472  FALSE Apache-2.0
#> 3  111749048  FALSE Apache-2.0
#> 4   16582848  FALSE Apache-2.0
```
