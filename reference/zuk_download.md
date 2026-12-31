# Download a curated checkpoint manifest

Downloads every file in a checkpoint's static manifest through `hfhub`
and returns their local paths without constructing a model. Repeated
calls reuse the Hub cache. Disk deletion remains the responsibility of
`hfhub`.

## Usage

``` r
zuk_download(model_id, revision = NULL, progress = interactive())
```

## Arguments

- model_id:

  A checkpoint ID returned by
  [`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md).

- revision:

  `NULL` to use the catalogue's immutable revision, or that exact
  revision string.

- progress:

  Logical; show expected-size and Hub download progress.

## Value

Invisibly, a named character vector of local manifest paths.

## Examples

``` r
# Which checkpoints can be prefetched, and how large they are.
zuk_models()[, c("model_id", "size_bytes", "cached")]
#>                          model_id size_bytes cached
#> 1 google/timesfm-2.5-200m-pytorch  925181104  FALSE
#> 2                amazon/chronos-2  477930472  FALSE
#> 3       autogluon/chronos-2-small  111749048  FALSE
#> 4             Datadog/Toto-2.0-4m   16582848  FALSE

# Downloading the pinned TimesFM checkpoint transfers about 925 MB.
if (FALSE) { # \dontrun{
paths <- zuk_download("google/timesfm-2.5-200m-pytorch")
names(paths)
} # }
```
