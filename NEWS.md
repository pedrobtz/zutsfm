# zutsfm (development version)

* Initial version.
* Toto 2.0 4M runs on zulm, the portfolio's native tensor runtime: its
  weights are read and its network runs without LibTorch. zulm is CPU-only,
  so a Toto handle is always on the CPU, and an explicit accelerator
  request falls back to it with a warning. TimesFM still runs on `torch`
  until it moves.
* Chronos-2 runs on zulm too, for both `amazon/chronos-2` and
  `autogluon/chronos-2-small`: every input mode, multivariate targets and
  past and known-future covariates included, matches the pinned reference
  without LibTorch, and its handle is always on the CPU. zulm computes on
  one thread unless told otherwise; `zulm::zl_threads()` sets more.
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
