# Register a model architecture

Associates an architecture key with a constructor. The constructor must
have the signature `function(config, weights)` and return a
[`new_zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_model.md).

## Usage

``` r
zuk_register_arch(architecture, constructor, overwrite = FALSE)

zuk_registry_has(architecture)

zuk_registry_archs()
```

## Arguments

- architecture:

  Character scalar key (matched against `config.json`).

- constructor:

  A function `function(config, weights)`.

- overwrite:

  Logical; if `FALSE` (default) re-registering an existing key errors.

## Value

`zuk_register_arch()` invisibly returns the architecture key;
`zuk_registry_has()` returns one logical value; and
`zuk_registry_archs()` returns the registered keys as a character
vector.

## Details

Registration changes only the current R session's constructor mapping.
It does not add a checkpoint to
[`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
or make an arbitrary model ID loadable through
[`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md).
The loader consults this registry only after resolving a checkpoint from
`zutsfm`'s package-owned curated catalogue. Architecture authors can use
[`zuk_check_architecture()`](https://pedrobtz.github.io/zutsfm/reference/zuk_check_architecture.md)
independently; catalogue inclusion requires the checkpoint's metadata,
immutable revision, licence, and numerical-parity evidence to be
reviewed in `zutsfm`.

## Examples

``` r
zuk_registry_has("timesfm")
#> [1] TRUE
zuk_registry_archs()
#> [1] "chronos2" "stub"     "timesfm"  "toto2"    "ttm"     
```
