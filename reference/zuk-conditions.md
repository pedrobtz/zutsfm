# Structured zutsfm conditions

Public engine failures inherit from `zuk_error`, one policy class, and
one leaf class. Consumers should branch on those classes and structured
fields, never on condition messages.

## Details

The policy classes are:

- `zuk_error_recoverable`: the request can be changed or another model
  can be selected.

- `zuk_error_external`: authentication, download, or network state may
  be retried or repaired outside the engine.

- `zuk_error_internal`: the checkpoint or architecture violates the
  engine contract and should not be retried unchanged.

## Leaf classes and fields

Every condition also has the standard `message` and `call` fields.

- `zuk_error_capability`: `model_id`, `revision`, `capability`,
  `requested`, and `supported`.

- `zuk_error_context_length`: `model_id`, `revision`, `requested`, and
  `supported`.

- `zuk_error_quantile_levels`: `model_id`, `revision`, `requested`, and
  `supported`.

- `zuk_error_device`: `requested_device` and `resolved_device`.

- `zuk_error_download`: `model_id`, `revision`, `file`, and the original
  `parent` condition when available.

- `zuk_error_checkpoint`: `model_id`, `revision`, `tensor`, `expected`,
  and `actual`.

- `zuk_error_contract`: `architecture`, `model_id`, `contract`,
  `expected`, and `actual`.

Fields that do not apply to a particular failure may be `NA` or `NULL`.

## Examples

``` r
error <- tryCatch(zuk_models("unknown"), error = identity)
inherits(error, "zuk_error_recoverable")
#> [1] TRUE
error$capability
#> [1] "catalogue_state"
```
