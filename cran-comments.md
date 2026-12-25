## Submission

This is the first submission of zutsfm.

## Test environments

R CMD check runs on GitHub Actions through the portfolio's shared
`r-cmd-check` workflow (pedrobtz/r-actions), which replaces win-builder, the
macOS builder and R-hub:

* macOS (latest), R release
* Windows (latest), R release and R-devel
* Ubuntu (latest), R release and R oldrel-1
* R-devel on Linux in the R-hub containers `clang23`, `ubuntu-clang` and
  `ubuntu-gcc16`

and locally:

* macOS 26 (aarch64-apple-darwin), R 4.6.2: `R CMD check --as-cran` on the
  built source tarball, with vignettes built, and again with
  `_R_CHECK_DEPENDS_ONLY_=true`

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new submission.

Locally, `devtools::check()` reports 0 errors, 0 warnings and 0 notes. With
`--as-cran` on the built tarball, the incoming-feasibility WARNING described
under Dependencies remains until zulm and zurand are on CRAN, beside a NOTE
that the local HTML Tidy is too old.

## Dependencies

zutsfm imports zulm, the tensor runtime its models run on, which depends on
zurand. Neither is on CRAN yet; both are submitted before this package, and
the `Remotes` field that points at their GitHub repositories is removed
before submission. Until then, the CRAN incoming-feasibility check warns
about that field and about zulm, and that warning is the only one: with it
switched off (`_R_CHECK_CRAN_INCOMING_=false`), the local `--as-cran`
checks above report only a NOTE that the local HTML Tidy is too old to
validate the manual.

## Network use and test scope

* No example, test or vignette downloads anything or contacts the Hugging
  Face Hub during `R CMD check`. Every example uses the weight-free `stub`
  model. `zuk_download()` is the only example in `\dontrun{}`, because it
  fetches a checkpoint of up to 925 MB.
* `zuk_models()` and `zuk_cache_status()` report whether a checkpoint is on
  disk by probing the `hfhub` cache with `local_files_only = TRUE`; they
  create nothing, so a check run under an empty `HOME` leaves it empty.
* The tests that need a real checkpoint (numerical parity against the pinned
  reference outputs, and the documented workflows on real weights) are
  opt-in behind `ZUK_RUN_CHECKPOINT_TEST` and skip otherwise. They run in the
  package's own CI on macOS, Windows and Linux, and pass for all four
  supported checkpoints.
* Every model runs on zulm, an ordinary package dependency with its tensor
  library vendored. No test needs Python, LibTorch or a GPU.
* The vignettes that use real checkpoints evaluate no chunks, since building
  them would download the weights. Their outputs were produced by running
  the code as written and are pasted in. The other two vignettes run against
  the `stub` model and guard chunks that need a suggested package with
  `requireNamespace()`.

## Licensing

The package's own code is MIT. The native TimesFM, Toto 2.0 and Chronos-2
ports are translations of the official Apache-2.0 Python implementations, so
those files are modified derivative works under Apache-2.0. Each carries a
modification notice and the upstream copyright, Google LLC, Datadog, Inc.
and Amazon.com, Inc. are listed in `Authors@R` as copyright holders, and
`inst/COPYRIGHTS` names every translated file, its pinned upstream revision
and the upstream NOTICE texts. The Apache licence is installed in
`inst/LICENSES/Apache-2.0.txt`. Checkpoint weights are not included.

## Method references

The three architectures are cited in the `Description` field: Das et al.
(2024) <doi:10.48550/arXiv.2310.10688>, Khwaja et al. (2026)
<doi:10.48550/arXiv.2605.20119> and Ansari et al. (2025)
<doi:10.48550/arXiv.2510.15821>.
