# Load a time-series foundation model from the Hugging Face Hub

Resolves a model's configuration, looks up the matching architecture
constructor in the registry, and returns a uniform
[`new_zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_model.md)
handle.

## Usage

``` r
zuk_pretrained(model_id, revision = NULL, device = NULL, reuse = TRUE, ...)
```

## Arguments

- model_id:

  Character scalar. A Hub repo id such as
  `"ibm-granite/granite-timeseries-ttm-r2"`, or `"stub"` for the
  built-in Stage 0 model.

- revision:

  Character scalar. A branch, tag, or commit SHA to pin. `NULL` uses the
  immutable revision in the catalogue for curated models and `"main"`
  for the built-in stub.

- device:

  `NULL`, `"auto"` or `"cpu"`; resolved through
  [`zuk_resolve_device()`](https://pedrobtz.github.io/zutsfm/reference/zuk_resolve_device.md).
  Models run on zulm, which is CPU-only, so a GPU request fails with a
  classed `zuk_error_device`.

- reuse:

  Logical; reuse an identical constructed handle from the bounded
  R-session cache. `FALSE` constructs a fresh handle without deleting
  files.

- ...:

  Load-affecting architecture options included in the resident cache key
  and made available through `config$load_options`.

## Value

A
[`new_zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_model.md).

## Details

The built-in `"stub"` model is fully wired: passing `"stub"` (or any id
beginning with `"stub"`) synthesises a config in memory and skips
download. For a supported real checkpoint the function resolves its
immutable catalogue revision, downloads the required manifest, reads the
safetensors weights with zulm, dispatches to the registered constructor,
and optionally retains the constructed handle in a bounded R-session
LRU. Scaffold and experimental checkpoints fail before download; use
[`zuk_download()`](https://pedrobtz.github.io/zutsfm/reference/zuk_download.md)
only when explicitly prefetching their files.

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
zuk_unload("stub")
```
