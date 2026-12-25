# zutsfm (development version)

* Initial version.
* `torch` and `safetensors` are no longer dependencies: every model runs
  on zulm, which reads the checkpoints itself, so nothing installs or
  loads LibTorch.
* `zuk_set_device()` is removed. `options(zuk.device = )` still sets the
  default that `zuk_resolve_device()` reads.
* `device` accepts `NULL`, `"auto"` and `"cpu"`, and resolves to the CPU.
  Any other value, `"cuda"` and `"mps"` included, is a classed
  `zuk_error_device` before a checkpoint is downloaded or loaded, where an
  accelerator used to fall back to the CPU with a warning.
* Toto 2.0 4M runs on zulm, the portfolio's native tensor runtime, which
  reads its weights and runs its network. zulm is CPU-only, so a Toto handle
  is always on the CPU.
* Chronos-2 runs on zulm too, for both `amazon/chronos-2` and
  `autogluon/chronos-2-small`: every input mode, multivariate targets and
  past and known-future covariates included, matches the pinned reference,
  and its handle is always on the CPU. zulm computes on
  one thread unless told otherwise; `zulm::zl_threads()` sets more.
* TimesFM 2.5 runs on zulm as well. Its decode past the first 128 values attends through a key-value cache
  held in zulm state tensors. Every parity fixture matches the pinned
  reference, and two new ones decode 300 and 1024 steps. Its handle is
  always on the CPU.
* A TimesFM handle refuses a horizon past 1024, the length of its quantile
  head, with a classed capability error, as the pre-flight check already
  did. Called directly, it used to fail with an out-of-bounds subscript.
* `zuk_download()`, and with it `zuk_pretrained()`, no longer refuses every
  checkpoint on Windows as the wrong size. hfhub caches files as symlinks,
  and the size check measured the link rather than the file (#41).
* Renamed from zukzeit to zutsfm before any CRAN release. Function,
  class and option names keep their `zuk` prefix.
* `autogluon/chronos-2-small` (28M parameters, 112 MB) is a supported
  catalogue row, pinned to revision `ddec0131`. It runs on the native Chronos-2
  port, which now accepts both pinned Chronos-2 configurations and refuses
  any other, including hybrids of the two.
* Chronos-2 parity now covers every input mode for both checkpoints:
  multivariate targets, past-only covariates, the full 8192-point context, and
  context truncation join the existing univariate, known-future covariate and
  independent-batch fixtures (#11).
