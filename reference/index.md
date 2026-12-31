# Package index

## All functions

- [`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) :
  Compose a foundation model inside a tidyverts model definition
- [`context_length()`](https://pedrobtz.github.io/zutsfm/reference/context_length.md)
  : Context length parameter (for tuning)
- [`forecast(`*`<model_tsfm>`*`)`](https://pedrobtz.github.io/zutsfm/reference/forecast.model_tsfm.md)
  : Forecast from a composed tidyverts foundation model
- [`forecast(`*`<zuk_model>`*`)`](https://pedrobtz.github.io/zutsfm/reference/forecast.zuk_model.md)
  : Forecast future values with a foundation model
- [`new_zuk_capabilities()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_capabilities.md)
  : Capability metadata for a time-series foundation model
- [`new_zuk_model()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_model.md)
  : Construct a model handle
- [`predict(`*`<zuk_fit>`*`)`](https://pedrobtz.github.io/zutsfm/reference/predict.zuk_fit.md)
  : Forecast from a fitted foundation model
- [`update(`*`<zuk_reg>`*`)`](https://pedrobtz.github.io/zutsfm/reference/update.zuk_reg.md)
  : Update a zutsfm model specification
- [`zuk-architecture-contract`](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md)
  : The zutsfm architecture contract
- [`zuk-conditions`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_recoverable`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_external`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_internal`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_capability`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_context_length`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_quantile_levels`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_device`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_download`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_checkpoint`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  [`zuk_error_contract`](https://pedrobtz.github.io/zutsfm/reference/zuk-conditions.md)
  : Structured zutsfm conditions
- [`zuk_cache_status()`](https://pedrobtz.github.io/zutsfm/reference/zuk_cache_status.md)
  : Inspect checkpoint disk and resident-handle cache state
- [`zuk_capabilities()`](https://pedrobtz.github.io/zutsfm/reference/zuk_capabilities.md)
  : Report the capabilities of a model
- [`zuk_check_architecture()`](https://pedrobtz.github.io/zutsfm/reference/zuk_check_architecture.md)
  : Verify an architecture against the zutsfm contract
- [`zuk_contract_version()`](https://pedrobtz.github.io/zutsfm/reference/zuk_contract_version.md)
  : The architecture contract version
- [`zuk_download()`](https://pedrobtz.github.io/zutsfm/reference/zuk_download.md)
  : Download a curated checkpoint manifest
- [`zuk_fit()`](https://pedrobtz.github.io/zutsfm/reference/zuk_fit.md)
  : Fit (bind) a foundation model to training history
- [`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
  : List curated time-series foundation-model checkpoints
- [`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md)
  : Load a time-series foundation model from the Hugging Face Hub
- [`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md)
  : A parsnip specification for time-series foundation models
- [`zuk_register_arch()`](https://pedrobtz.github.io/zutsfm/reference/zuk_register_arch.md)
  [`zuk_registry_has()`](https://pedrobtz.github.io/zutsfm/reference/zuk_register_arch.md)
  [`zuk_registry_archs()`](https://pedrobtz.github.io/zutsfm/reference/zuk_register_arch.md)
  : Register a model architecture
- [`zuk_resolve_device()`](https://pedrobtz.github.io/zutsfm/reference/zuk_resolve_device.md)
  : Resolve a compute device
- [`zuk_run_batches()`](https://pedrobtz.github.io/zutsfm/reference/zuk_run_batches.md)
  : Run a model over many series in batches
- [`zuk_unload()`](https://pedrobtz.github.io/zutsfm/reference/zuk_unload.md)
  : Unload resident model handles
