# CLAUDE.md

<!-- markdownlint-disable-next-line MD013 -->
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Shared conventions

<!-- r-skills: shared-rules -->

The portfolio's shared rules (`workflow`, `r-package`, `ci`, `native-code`,
`correctness`, `assurance`) come from the
[r-skills](https://github.com/pedrobtz/r-skills) plugin's `rules/`, loaded at
session start because of the marker above. Never copy them here. Where this
file and a shared rule disagree, this file wins for this package. Cloud
sessions do not load the plugin and run without them.

## What this is

zutsfm runs open time-series foundation models natively in R. It downloads
pinned checkpoints from the Hugging Face Hub, builds the network in R, and
returns quantile forecasts through one framework-neutral engine. Plain R,
fabletools (`TSFM()`, `as_fable()`) and parsnip (`zuk_reg()`) are adapters
over that engine. The motivating downstream consumer is `tsai`, but zutsfm
never depends on it, selects models or implements fallback policy. Python is
never a runtime dependency. It is used only offline, to generate parity
fixtures (`.agents/generate-*-reference.py`). Exported functions carry the
`zuk_` prefix from the package's earlier name, zukzeit.

The design is [`.agents/plan.md`](.agents/plan.md) (architecture and public
contract) plus [`.agents/consumer-api.md`](.agents/consumer-api.md) (the
surface downstream packages rely on). [`.agents/design.md`](.agents/design.md)
indexes them. [`.agents/roadmap.md`](.agents/roadmap.md) holds the stages and
gates. These documents outrank this file. Its wider context is
[RFC 0002](https://github.com/pedrobtz/packages/blob/main/rfcs/started/0002-time-series-foundation-models.md).

## Current state

Verified 2026-12-25 on `main`. TimesFM 2.5, Toto 2.0 4M and Chronos-2 run on R
`torch`, and each passes conformance and pinned CPU parity. The TTM scaffold
is registered, but its forward pass aborts and it is outside 0.1.0. Stages 0
to 5 are closed. Stage 6 (#11) is open, because no parity fixture covers
Chronos-2 multivariate or past-only-covariate input. Stage 7 (#12), release
hardening, remains.

The runtime is moving from `torch` to zulm (Stages 8 to 11, #19 to #22). The
branch `zulm-runtime` holds the Toto port. That move is the maintainer's
decision. Do not start it from here.

## Versions and dependents

The current version's parent issue is #4, for `v0.1.0`. No package depends on
zutsfm yet. Its sibling dependencies are zulm and zurand, through `Remotes`.
They are on the `zulm-runtime` branch (Stage 8), not yet on `main`.

## Commands

Beyond the shared commands:

```sh
# Real-checkpoint tests: name the architectures, or "true" for all three.
ZUK_RUN_CHECKPOINT_TEST=toto2 Rscript -e 'testthat::test_local(".")'  # 16 MB
ZUK_RUN_CHECKPOINT_TEST=true  Rscript -e 'testthat::test_local(".")'  # ~1.4 GB

# Release-oriented check of the built tarball.
R CMD build --no-build-vignettes .
R CMD check --as-cran zutsfm_*.tar.gz
```

Tests that touch a tensor need the LibTorch runtime as well as the torch
package: `Rscript -e 'torch::install_torch()'`. The daily loop is the plain
suite. The checkpoint tiers are occasional, and CI runs them (see below).

## Architecture

- `R/catalogue.R` is the package-owned checkpoint catalogue. `zuk_models()`
  reads it offline. `R/registry.R` maps architectures to constructors, and
  `zuk_register_arch()` never adds catalogue rows or support claims.
- `R/hub.R` and `R/lifecycle.R` cover downloads (through hfhub, pinned
  revision, size-checked), the `config.json` and safetensors reads, and the
  resident-handle LRU (`options(zuk.max_loaded_models)`).
- `R/contract.R`, `R/conformance.R` and `R/capabilities.R` define the
  execution contract (v1 univariate, v2 grouped targets and covariates; see
  [`.agents/contract-v2.md`](.agents/contract-v2.md)), the
  `zuk_check_architecture()` harness, and the pre-flight checks.
- `R/batching.R` holds validation, truncation, batching and device
  resolution. `R/forecast.R` builds the `zuk_forecast` object.
- Each architecture is `R/arch-<name>.R` (config and capabilities) plus
  `<name>-module.R`, `<name>-state.R` (weight map) and `<name>-inference.R`.
- `R/fable.R`, `R/fit.R` and `R/parsnip.R` are the adapters.

## Invariants that are easy to break

- **Two gates before support.** A checkpoint is `supported` only after it
  passes `zuk_check_architecture()` conformance and numerical parity against
  committed fixtures pinned to an upstream source and checkpoint revision.
  Never claim a model before both pass.
- **Capability metadata describes executable behaviour only.** A capability
  flag, horizon or quantile level that no code path runs is a false claim to
  `tsai`'s selection, not a placeholder.
- **Adapters stay in `Suggests`.** fabletools, parsnip, dials and the rest are
  reached through `rlang::check_installed()`. The engine must work with none
  of them installed.
- **Normal tests use no network and no Python.** Downloads run only under
  `ZUK_RUN_CHECKPOINT_TEST`, and fixtures are replayed from disk.
- **The catalogue names the architecture.** Sniffing `config.json` is only a
  fallback: deriving it from the file once made two of the three supported
  checkpoints unloadable.

## Testing

- **Fixtures:** `tests/testthat/fixtures/<architecture>/` holds pairs of
  `<case>.json` and `<case>-context-<n>.f32`, one set per architecture
  (`timesfm`, `toto`, `chronos2`). The cases, generators and pinned revisions
  are in [`tests/testthat/fixtures/README.md`](tests/testthat/fixtures/README.md).
  Regenerate them only with the frozen Python environment of the matching
  `.agents/*-reference-requirements.txt`.
- **Parity tests:** `test-parity-<architecture>.R` replays the fixtures
  against the real checkpoint, gated by `ZUK_RUN_CHECKPOINT_TEST`.
- **Helpers:**
  - `helper-torch.R`: `skip_if_no_torch()` checks for LibTorch, not just the
    torch package.
  - `helper-checkpoint.R`: the per-architecture checkpoint gate.
  - `helper-close.R`: float32 closeness as `atol + rtol * |expected|`.
  - `helper-timesfm.R` and `helper-toto.R`: synthetic-weight models for
    structural invariants with no download. Chronos-2 has no such helper yet.
- **Tiers:** the fixtures README counts 612 tests by default, 655 with
  `toto2`, and 787 with `true`.

## Continuous integration

- `R-CMD-check.yaml` calls r-actions `r-cmd-check.yml` with `profile: auto`.
  It runs weekly on Sunday at 15:41 UTC. No leg installs LibTorch, which is
  the proof that the suite skips cleanly the way CRAN will run it. Its
  `pre-install`, `.github/ci-binaries.R`, gives the R-devel Linux legs their
  dependencies as cran.r-universe.dev binaries. clang23's flang cannot build
  quadprog from source.
- `coverage.yaml` calls `coverage.yml`. Tests that need LibTorch skip there.
- `pkgdown.yaml` calls `pkgdown.yml`.
- `assurance.yaml` calls `assurance.yml` with `ungated-jobs: fail`. It holds
  [`.agents/assurance.md`](.agents/assurance.md) to the standard.
- `models.yaml` is the package's own workflow, gated through `changes.yml`. It
  exists because r-actions cannot install LibTorch after the dependencies or
  cache checkpoints. It runs three jobs:
  - `libtorch`: R CMD check with LibTorch.
  - `parity-small`: Toto parity on every gated pull request.
  - `parity`: all three checkpoints, full profile only (weekly, dispatch or
    `full-ci`).
- `.github/dependabot.yml` ignores pip in `/.agents`, because the fixture
  generators' environment is frozen on purpose.
