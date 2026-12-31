# Inspect checkpoint disk and resident-handle cache state

Returns one row per catalogue checkpoint and resident-device
combination. A checkpoint without a resident handle has one disk-only
row.

## Usage

``` r
zuk_cache_status()
```

## Value

A data frame with columns:

- `model_id`, `revision`: character checkpoint identity.

- `device`: character resolved device, or `NA` for a disk-only row.

- `disk_cached`: logical indicating whether every manifest file is
  local; `NA` when no manifest is defined.

- `resident`: logical indicating whether a constructed handle is loaded.

- `size_bytes`: numeric static checkpoint-size estimate.

- `last_used`: `POSIXct` cache-access time, or `NA` for a disk-only row.

## Examples

``` r
model <- zuk_pretrained("stub")
zuk_cache_status()
#>                                model_id
#> 1       google/timesfm-2.5-200m-pytorch
#> 2                      amazon/chronos-2
#> 3             autogluon/chronos-2-small
#> 4                   Datadog/Toto-2.0-4m
#> 5 ibm-granite/granite-timeseries-ttm-r2
#> 6                                  stub
#>                                   revision device disk_cached resident
#> 1 1d952420fba87f3c6dee4f240de0f1a0fbc790e3   <NA>       FALSE    FALSE
#> 2 29ec3766d36d6f73f0696f85560a422f50e8498c   <NA>       FALSE    FALSE
#> 3 ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a   <NA>       FALSE    FALSE
#> 4 8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9   <NA>       FALSE    FALSE
#> 5 d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f   <NA>       FALSE    FALSE
#> 6                                     main    cpu          NA     TRUE
#>   size_bytes           last_used
#> 1  925181104                <NA>
#> 2  477930472                <NA>
#> 3  111749048                <NA>
#> 4   16582848                <NA>
#> 5    3240592                <NA>
#> 6          0 2026-12-31 14:08:17
zuk_unload("stub")
```
