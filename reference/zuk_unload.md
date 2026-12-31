# Unload resident model handles

Removes matching strong references from the current R session.
Downloaded files are not deleted.

## Usage

``` r
zuk_unload(model_id = NULL, revision = NULL, device = NULL)
```

## Arguments

- model_id, revision, device:

  Optional filters; `NULL` matches every value.

## Value

Invisibly, the number of resident handles removed.

## Examples

``` r
model <- zuk_pretrained("stub")
zuk_cache_status()$resident
#> [1] FALSE FALSE FALSE FALSE FALSE  TRUE

# Evict one checkpoint, or every resident handle with no arguments.
zuk_unload("stub")
zuk_cache_status()$resident
#> [1] FALSE FALSE FALSE FALSE FALSE
```
