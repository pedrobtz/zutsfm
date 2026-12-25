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
* Renamed from zukzeit to zutsfm before any release. Function, class and
  option names keep their `zuk` prefix.
