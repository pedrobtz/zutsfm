# Changelog

## zutsfm 0.1.0

- Initial version.
- Three supported checkpoints run natively on zulm, the portfolio’s
  tensor runtime, on the CPU, with no Python and no LibTorch: TimesFM
  2.5 (`google/timesfm-2.5-200m-pytorch`), Toto 2.0 4M
  (`Datadog/Toto-2.0-4m`) and Chronos-2 (`amazon/chronos-2` and
  `autogluon/chronos-2-small`). Each matches committed outputs of its
  pinned official implementation, and each passes
  [`zuk_check_architecture()`](https://pedrobtz.github.io/zutsfm/reference/zuk_check_architecture.md).
- Chronos-2 takes grouped inputs (contract 1.1): multivariate targets,
  and past-only and known-future covariates.
- [`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
  is an offline, package-owned checkpoint catalogue with capability,
  size and licence columns.
  [`zuk_download()`](https://pedrobtz.github.io/zutsfm/reference/zuk_download.md),
  [`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md),
  [`zuk_cache_status()`](https://pedrobtz.github.io/zutsfm/reference/zuk_cache_status.md)
  and
  [`zuk_unload()`](https://pedrobtz.github.io/zutsfm/reference/zuk_unload.md)
  separate the disk cache from a bounded cache of constructed handles.
- Every engine error has a leaf class under `zuk_error` and one policy
  class: `zuk_error_recoverable`, `zuk_error_external` or
  `zuk_error_internal`.
- Adapters, all optional:
  [`forecast()`](https://generics.r-lib.org/reference/forecast.html) and
  [`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) in
  plain R,
  [`fabletools::as_fable()`](https://fabletools.tidyverts.org/reference/as-fable.html)
  and [`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md)
  for the tidyverts, and
  [`zuk_fit()`](https://pedrobtz.github.io/zutsfm/reference/zuk_fit.md)
  and the
  [`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md)
  parsnip model for tidymodels.
- `device` is `NULL`, `"auto"` or `"cpu"`: zulm computes on the CPU. Any
  other value is a classed `zuk_error_device` before anything is
  downloaded.
- Chronos-2 sorts each forecast step over its trained quantile levels
  before taking the requested ones, so intermittent series no longer
  fail with “crossing predictive quantiles”
  ([\#52](https://github.com/pedrobtz/zutsfm/issues/52)). A series’
  forecast no longer depends on the horizons of other series in the same
  call ([\#56](https://github.com/pedrobtz/zutsfm/issues/56)), and
  Chronos-2 and Toto handles no longer keep a double-precision copy of
  the weights, about 213 MB for Chronos-2 Small
  ([\#60](https://github.com/pedrobtz/zutsfm/issues/60)).
- Every port checks each tensor’s shape and storage type, and each
  pinned configuration field, when it loads, so an incompatible
  checkpoint is a `zuk_error_checkpoint` before any handle is cached
  ([\#50](https://github.com/pedrobtz/zutsfm/issues/50),
  [\#67](https://github.com/pedrobtz/zutsfm/issues/67),
  [\#68](https://github.com/pedrobtz/zutsfm/issues/68),
  [\#71](https://github.com/pedrobtz/zutsfm/issues/71)). Error text from
  a downloaded file or an upstream package is shown as text and never
  run as a message template
  ([\#51](https://github.com/pedrobtz/zutsfm/issues/51)).
- Input that used to be forecast silently wrong is refused with a
  recoverable `zuk_error_capability` or `zuk_error_context_length`: a
  series whose last value is `NA`
  ([\#55](https://github.com/pedrobtz/zutsfm/issues/55)); in a grouped
  task, an `NA` after a row’s first observation
  ([\#57](https://github.com/pedrobtz/zutsfm/issues/57)); a `tsibble`
  with several key variables (use
  [`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md)),
  duplicated series-and-index rows
  ([\#53](https://github.com/pedrobtz/zutsfm/issues/53)), or implicit
  gaps ([\#65](https://github.com/pedrobtz/zutsfm/issues/65));
  covariates that are not finite numbers, and a `future` frame whose
  index does not match the forecast
  ([\#58](https://github.com/pedrobtz/zutsfm/issues/58)); a Toto context
  shorter than one 32-point patch
  ([\#69](https://github.com/pedrobtz/zutsfm/issues/69)); a vector `h`,
  a value beyond the float32 range, or a
  [`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md)
  `context_length` that is not one positive whole number
  ([\#61](https://github.com/pedrobtz/zutsfm/issues/61),
  [\#62](https://github.com/pedrobtz/zutsfm/issues/62)).
- A `Date` index of whole months, quarters or years is extended by
  calendar months
  ([\#64](https://github.com/pedrobtz/zutsfm/issues/64)), and
  [`predict()`](https://rdrr.io/r/stats/predict.html) on a
  [`zuk_fit()`](https://pedrobtz.github.io/zutsfm/reference/zuk_fit.md)
  forecasts each `new_data` row at the step its index names
  ([\#54](https://github.com/pedrobtz/zutsfm/issues/54)).
- A covariate request to a univariate model, a handle restored with
  [`readRDS()`](https://rdrr.io/r/base/readRDS.html), and an
  out-of-range `options(zuk.max_loaded_models)` raise a classed,
  recoverable `zuk_error`
  ([\#59](https://github.com/pedrobtz/zutsfm/issues/59),
  [\#61](https://github.com/pedrobtz/zutsfm/issues/61)).
- Renamed from zukzeit to zutsfm before any release. Function, class and
  option names keep their `zuk` prefix.
