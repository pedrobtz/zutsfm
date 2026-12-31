# Resolve a compute device

Returns the device a model runs on. Every model runs on zulm, which is
CPU-only until it has a GPU backend, so `"auto"` (the default,
overridable with `options(zuk.device = ...)`) and `"cpu"` both resolve
to `"cpu"`. Any other request, a GPU such as `"cuda"` or `"mps"`
included, fails with a classed `zuk_error_device` before a model is
loaded.

## Usage

``` r
zuk_resolve_device(device = NULL)
```

## Arguments

- device:

  `"auto"`, `"cpu"`, or `NULL` to read the `zuk.device` option.

## Value

`"cpu"`.

## Examples

``` r
zuk_resolve_device()
#> [1] "cpu"

# A GPU request is a recoverable, classed error.
tryCatch(zuk_resolve_device("cuda"), zuk_error_device = function(e) {
  e$requested_device
})
#> [1] "cuda"
```
