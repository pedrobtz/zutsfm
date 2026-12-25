# zutsfm 0.1.0

* Initial version.
* Three supported checkpoints run natively on zulm, the portfolio's tensor
  runtime, on the CPU, with no Python and no LibTorch: TimesFM 2.5
  (`google/timesfm-2.5-200m-pytorch`), Toto 2.0 4M (`Datadog/Toto-2.0-4m`)
  and Chronos-2 (`amazon/chronos-2` and `autogluon/chronos-2-small`). Each
  matches committed outputs of its pinned official implementation, and each
  passes `zuk_check_architecture()`.
* Chronos-2 takes grouped inputs (contract 1.1): multivariate targets, and
  past-only and known-future covariates.
* `zuk_models()` is an offline, package-owned checkpoint catalogue with
  capability, size and licence columns. `zuk_download()`, `zuk_pretrained()`,
  `zuk_cache_status()` and `zuk_unload()` separate the disk cache from a
  bounded cache of constructed handles.
* Every engine error has a leaf class under `zuk_error` and one policy class:
  `zuk_error_recoverable`, `zuk_error_external` or `zuk_error_internal`.
* Adapters, all optional: `forecast()` and `as.data.frame()` in plain R,
  `fabletools::as_fable()` and `TSFM()` for the tidyverts, and `zuk_fit()`
  and the `zuk_reg()` parsnip model for tidymodels.
* `device` is `NULL`, `"auto"` or `"cpu"`: zulm computes on the CPU. Any
  other value is a classed `zuk_error_device` before anything is downloaded.
* Chronos-2 sorts each forecast step over its trained quantile levels
  before taking the requested ones, so intermittent series no longer fail
  with "crossing predictive quantiles" (#52). A series' forecast no longer
  depends on the horizons of other series in the same call (#56), and
  Chronos-2 and Toto handles no longer keep a double-precision copy of the
  weights, about 213 MB for Chronos-2 Small (#60).
* Every port checks each tensor's shape and storage type, and each pinned
  configuration field, when it loads, so an incompatible checkpoint is a
  `zuk_error_checkpoint` before any handle is cached (#50, #67, #68, #71).
  Error text from a downloaded file or an upstream package is shown as text
  and never run as a message template (#51).
* Input that used to be forecast silently wrong is refused with a
  recoverable `zuk_error_capability` or `zuk_error_context_length`: a series
  whose last value is `NA` (#55); in a grouped task, an `NA` after a row's
  first observation (#57); a `tsibble` with several key variables (use
  `TSFM()`), duplicated series-and-index rows (#53), or implicit gaps
  (#65); covariates that are not finite numbers, and a `future` frame whose
  index does not match the forecast (#58); a Toto context shorter than one
  32-point patch (#69); a vector `h`, a value beyond the float32 range, or
  a `zuk_reg()` `context_length` that is not one positive whole number
  (#61, #62).
* A `Date` index of whole months, quarters or years is extended by calendar
  months (#64), and `predict()` on a `zuk_fit()` forecasts each `new_data`
  row at the step its index names (#54).
* A covariate request to a univariate model, a handle restored with
  `readRDS()`, and an out-of-range `options(zuk.max_loaded_models)` raise a
  classed, recoverable `zuk_error` (#59, #61).
* Renamed from zukzeit to zutsfm before any release. Function, class and
  option names keep their `zuk` prefix.
