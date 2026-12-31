# The architecture contract version

The version of the contract described in
`?`[zuk-architecture-contract](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md)
that this installation of zutsfm implements. Stamped onto every
[`new_zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_model.md).

## Usage

``` r
zuk_contract_version()
```

## Value

A [package_version](https://rdrr.io/r/base/numeric_version.html).

## Examples

``` r
zuk_contract_version()
#> [1] ‘1.1.0’

# Grouped inputs are available from 1.1.0 onwards.
zuk_contract_version() >= package_version("1.1.0")
#> [1] TRUE
```
