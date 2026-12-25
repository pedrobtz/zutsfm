# `zutsfm` roadmap

`zutsfm` is an inference engine for running open time-series foundation models
natively in R.

**North star:** given a supported pretrained checkpoint and numeric history,
load the model, run it locally on [zulm](https://github.com/pedrobtz/zulm),
the portfolio's native tensor runtime, and return predictive quantiles
through one stable interface.

This roadmap is release-driven. It defines exactly what `0.1.0` means, the
ordered stages required to reach it, and the work deliberately deferred until
after it.

*Last reviewed: 2026-12-25.*

---

## Current status

The engine runs the pinned TimesFM 2.5, Toto 2.0 4M, and Chronos-2 checkpoints
natively, each passing its architecture-conformance and numerical-parity gates.
All three release models are implemented and the grouped-input contract that
Chronos-2 needs is shipped. Stages 5 and 6 are closed.

The runtime moved from R `torch` to zulm before `0.1.0` (zulm's design,
D33; see [zulm is the runtime](#zulm-is-the-runtime-before-010)). Toto has run
on zulm since Stage 8, Chronos-2 since Stage 9 and TimesFM since Stage 10.
Stage 11 removed `torch`, so zulm is the only runtime. Stage 12 ran the full
CI set and found no failure. Stage 7 hardened the release and set
`Version: 0.1.0`. Stage 13 reviewed the whole package, fixed its five
blocking findings and the required ones that needed no design decision, and
recorded the rest with their reasons. Every stage to `0.1.0` is complete:
r-universe is next, and CRAN is deferred, not dropped.

| Architecture | Current state | `0.1.0` role |
|---|---|---|
| `stub` | Works end to end; random-walk test fixture | Keeps engine and adapter tests fast |
| `ttm` | Registered scaffold; forward pass aborts | Deferred: the selected TTM-R2 checkpoint is point-forecasting, not native-quantile |
| `timesfm` | Native on zulm, no LibTorch; conformance and pinned CPU parity pass, the decode through its key-value cache included, on every OS | **Implemented `0.1.0` general quantile model** |
| `toto2` | Native on zulm, no LibTorch; conformance and pinned CPU parity pass on every OS | **Implemented `0.1.0` efficient probabilistic model** |
| `chronos2` | Native on zulm, no LibTorch; conformance and pinned CPU parity pass for `amazon/chronos-2` and `autogluon/chronos-2-small`, every input mode, on every OS | **Implemented `0.1.0` multivariate/covariate model** |

The repository already contains useful foundations:

- an architecture constructor registry behind a package-owned curated
  checkpoint catalogue and Hub configuration resolver;
- capability metadata and pre-flight checks;
- a versioned architecture contract and executable conformance harness;
- panel batching, context truncation, and device resolution, CPU-only;
- a quantile-based `zuk_forecast` object backed by `distributional`;
- plain-R, fabletools conversion, `TSFM()` composition, and tidymodels adapters;
- stub-based tests of the core execution path, plus opt-in real-checkpoint
  smoke tests covering all four user journeys.

The documentation gaps the review of 2026-09-23 found, a README, a
`Description`, an `inst/COPYRIGHTS` and a `cran-comments.md` that named
TimesFM alone, were closed in Stage 7. TTM has no weight map, module, or
forward pass and remains outside `0.1.0`. The catalogue landscape was also
re-read on 2026-09-23; see [Landscape review](#landscape-review-2026-09-23)
for what changed upstream and what it means for the releases after `0.1.0`.

---

## Goal for `0.1.0`

`0.1.0` is the first useful portfolio proof of the package's premise:

> A user can choose among pinned TimesFM 2.5, Toto 2.0 4M, and Chronos-2
> checkpoints and produce numerically correct zero-shot forecasts locally,
> on the native zulm runtime, through the plain-R API and the primary R
> forecasting adapters. A downstream package such as `tsai` can discover their distinct
> costs and capabilities, reuse handles, and safely recover around the engine
> through a stable programmatic API.

The three models are complementary: TimesFM is the general quantile baseline,
Toto is the small deployment model, and Chronos-2 proves multivariate targets
plus past and future-known covariates. No checkpoint is supported before both
conformance and numerical-parity gates pass.

### Required user journeys

All four surfaces must work from a clean installation. The example uses
TimesFM; equivalent smoke tests must run for Toto and Chronos-2, with
contract-v2 inputs exercised for Chronos-2:

```r
# Plain R
model <- zuk_pretrained(
  "google/timesfm-2.5-200m-pytorch",
  revision = "<pinned-commit-sha>"
)
fc <- forecast(model, history, h = 12, index = "date", target = "value")
as.data.frame(fc)

# tidyverts
fc |> fabletools::as_fable()

# composable tidyverts model definition
fits <- fabletools::model(
  history,
  timesfm = TSFM(
    value,
    model_id = "google/timesfm-2.5-200m-pytorch",
    revision = "<pinned-commit-sha>"
  )
)
fabletools::forecast(fits, h = 12)

# tidymodels
spec <- zuk_reg() |>
  parsnip::set_engine(
    "zutsfm",
    model_id = "google/timesfm-2.5-200m-pytorch",
    revision = "<pinned-commit-sha>",
    index = "date"
  )
parsnip::fit(spec, value ~ 1, data = history)
```

### Release acceptance criteria

`0.1.0` is complete only when all of the following are true:

- **Native execution:** TimesFM 2.5, Toto 2.0 4M, and Chronos-2 weights are
  downloaded, cached, loaded into zulm parameter stores, and evaluated as
  zulm graphs without Python, Brulee, or LibTorch at runtime.
- **Numerical correctness:** each checkpoint has committed golden fixtures
  generated by a pinned official reference implementation and passes them on
  CPU within a documented `atol`/`rtol` tolerance.
- **Contract conformance:** all three models pass their applicable
  `zuk_check_architecture()` checks, including shape, finite output, monotone
  quantiles, context limits, and batch/loop agreement.
- **Honest scope:** every advertised capability has an executable path.
  Contract v1 remains valid for univariate quantile consumers; contract v2
  represents grouped targets and past/future covariates for Chronos-2.
  Unsupported sample-path, point-only, imputation, and fine-tuning requests
  fail before inference.
- **Usable core:** single-series and panel forecasts work through `forecast()`;
  checkpoint provenance and weight licence are visible on the model handle;
  the offline catalogue, explicit download, bounded handle reuse, cache status,
  and unload APIs satisfy the `tsai` consumer contract.
- **Typed failures:** every public engine error has a leaf class and one policy
  parent so consumers can distinguish fallback, retry-later, and bug outcomes
  without matching message text.
- **Working adapters:** fabletools conversion and a real `parsnip::fit()` plus
  `predict()` pass end-to-end tests; `TSFM()` works inside
  `fabletools::model()`. Optional adapters remain in `Suggests`.
- **Safe execution:** inference is deterministic and quiet by default, responds
  to interrupts between batches, cleans up execution state, and never returns
  a partial forecast.
- **Release quality:** generated documentation exists; examples do not download
  weights during checks; local and GitHub `R CMD check` report zero errors and
  zero warnings; the README describes only features that actually work.
- **Reproducibility:** every supported model ID, checkpoint SHA, configuration,
  fixture generator, expected output, and tolerance is recorded in the
  repository.

CPU inference is the required portability baseline, and the only one: zulm
has no GPU backend yet, so `device` resolves to the CPU for every port on
zulm. CUDA and MPS return when zulm gains a backend (its design, §17,
question 5); they are not a blocker for `0.1.0`.

### Explicitly not required for `0.1.0`

- any fourth supported real model, including TTM, Granite PatchTST-FM,
  Sundial, TiRex-2, or another checkpoint family;
- a Brulee runtime backend, or any runtime other than zulm;
- a GPU device: zulm is CPU-only;
- point-only output, sample paths, reconstruction/imputation, conformal
  calibration, or reconciliation helpers;
- fine-tuning, LoRA, mixed precision, or distributed execution;
- `modeltime`, recipe, `autoplot()`, or `as_tibble()` adapters;
- a fully declarative shared preprocessing framework; common code is extracted
  only where the three release ports demonstrate genuine duplication;
- CRAN acceptance. The release must be CRAN-ready in quality, but it reaches
  users through r-universe, built from `main`, before any CRAN submission.

---

## Architectural decisions for `0.1.0`

### Three native models define the release

The engine contract promises predictive quantiles. The official
[TimesFM 2.5 model card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
documents a point forecast plus 10 output channels containing the mean and
0.1–0.9 quantiles. It therefore exercises the package's actual contract without
an invented uncertainty layer.

TimesFM remains the reference implementation and completed baseline. Toto 2.0
4M adds a small, CPU-friendly probabilistic checkpoint without first requiring
a new output type. Chronos-2 adds the release's richer input contract:
multivariate targets and past/future-known covariates with requested quantiles.
Each port owns its native module and pinned parity evidence.

The official
[TTM-R2 model card](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2)
describes that release as serving point-forecasting use cases. TTM remains a
good future CPU-friendly model, but supporting it honestly requires the engine
to represent point-only output rather than claiming native quantiles.

### zulm is the runtime before `0.1.0`

Decided by the maintainer on 2026-10-14 and recorded as D33 in
[zulm's design](https://github.com/pedrobtz/zulm/blob/main/.agents/design.md)
(§1.2, §7.9), then confirmed for this release on 2026-12-25 (#4): `zutsfm`
uses [zulm](https://github.com/pedrobtz/zulm) only, and R `torch` leaves its
`Imports` before `0.1.0`. RFC 0002 §6 in `pedrobtz/packages` records the
same.

- **Why.** `torch` needs the LibTorch runtime, a separate download that
  CRAN's and r-universe's machines do not have, so no CRAN check could
  execute a port. zulm is an R package with
  its tensor library vendored: what installs is what runs, and the parity
  gates can replay on every OS. It is the portfolio's own runtime, so a
  missing operation is an issue in a repository we control.
- **What moves to zulm.** Each network becomes a zulm graph, built once per
  input shape through `zl_graph_cache()` over a `zl_params()` store filled
  by name. Preprocessing stays in R on doubles (zulm D39): scalers, `asinh`,
  patching, masks, quantile selection and crossing repair, as the reference
  implementations compute them outside the network.
- **What it costs.** zulm is CPU-only until it has a GPU backend, so
  `device` resolves to the CPU; that is the only device the parity fixtures
  certified anyway. zulm and zurand reach this package through `Remotes:`
  until both are on CRAN; see [Remotes stay for
  `0.1.0`](#remotes-stay-for-010).
- **Order.** By size and difficulty: Toto 2.0 4M (16 MB, one pass) in
  Stage 8, Chronos-2 (478 MB, one pass) in Stage 9, TimesFM 2.5 (925 MB,
  autoregressive decode over state tensors) in Stage 10, then Stage 11
  removes `torch`. Since Stage 10 every port is on zulm, and Stage 11
  deleted `R/runtime.R` with `torch`.

### Remotes stay for `0.1.0`

Decided in Stage 7, on 2026-12-25: `DESCRIPTION` keeps
`Remotes: pedrobtz/zulm, pedrobtz/zurand` for `0.1.0`.

- **Why.** `0.1.0` goes to r-universe from `main`, and r-universe builds
  zulm and zurand beside it, so the field costs nothing there and lets
  `pak::pak("pedrobtz/zutsfm")` resolve both siblings from GitHub. CRAN is
  deferred, not dropped, and neither sibling is on CRAN yet, so dropping the
  field now would only break the GitHub install.
- **When it goes.** At CRAN submission, after zulm and zurand are accepted.
  CRAN refuses a package with `Remotes:`, so `pkg-submit` removes it then;
  `cran-comments.md` says so.

### Brulee is not a `0.1.0` backend

Brulee remains useful as prior art and as an independent source of Chronos-2
reference behaviour. It is not the implementation foundation for this package:

- `0.1.0` must prove native model ownership inside `zutsfm`;
- an adapter over another high-level R interface obscures the engine boundary;
- the removed wrapper was unverified and had correctness and lifecycle defects;
- using it would expand the release surface without validating the native
  loader or architecture path.

Chronos-2 therefore entered the supported catalogue only through a native
port that passes the same conformance and parity gates as TimesFM, in Stage 6.

### Contract v2 extends rather than replaces contract v1

The existing univariate quantile contract remains supported unchanged:

```text
predict_fn(context, h, quantile_levels) -> matrix[h, q]

predict_batch_fn(contexts, horizons, quantile_levels, device)
  -> list(matrix[h, q])
```

Contract v2 adds typed grouped targets and optional past/future covariate
channels for Chronos-2. Existing TimesFM callers and model ports continue to use
contract v1 without synthetic empty inputs. Toto may advertise only the subset
that is implemented and parity-tested. The `samples` capability remains
`FALSE` until the later Sundial stage provides a sample-return channel.

### Adapters stay outside the engine

The core remains usable without hardhat, parsnip, fabletools, tsibble, or
modeltime. Those packages stay in `Suggests`, and adapter failures may not block
package loading or plain-R inference.

### The consumer API is a release contract

The surface in [`consumer-api.md`](./consumer-api.md) is required for `0.1.0`.
The downstream consumer lives in the
[`harus`](https://github.com/pedrobtz/harus) repository; these documents have
called it `tsai`, and whether it keeps the repository name or the working
name is an open decision recorded in its own roadmap. It creates no reverse
dependency, but it must
be able to enumerate supported checkpoints offline, prefetch weights, reuse a
constructed handle, branch on classed failures, and use `TSFM()` inside
fabletools. Selection, fallback policy, backtesting, and LLM orchestration stay
outside `zutsfm`.

The consumer `0.1.0` ships for is
[pedrobtz/Strom](https://github.com/pedrobtz/Strom) (#4, 2026-12-25). It
needs Chronos-2 on the CPU with past-only input and the quantiles 0.1, 0.5
and 0.9, from `autogluon/chronos-2-small` (28M parameters), a supported
catalogue row since Stage 6. Its call is a committed test (the consumer's
route in `test-parity-chronos2.R`), and it has passed on zulm since Stage 9.

---

## Target model catalogue

The catalogue is curated rather than exhaustive. A model belongs on the list
when it is important to users, has official downloadable weights and reference
code, adds a capability or deployment profile not already covered, and can
plausibly be maintained as a native R implementation.

Priority meanings:

- **P0 — release commitment:** a model on the current release critical path;
- **P1 — core target:** an important, permissively licensed family that `zutsfm`
  intends to support;
- **P2 — conditional target:** valuable, but blocked by a contract extension,
  unusual runtime requirements, or restrictive weight terms.

| Priority | Family and canonical checkpoint | Why it matters | Native output | Weight licence | Main blocker |
|---|---|---|---|---|---|
| **P0** | [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) | General quantile baseline with long context | Point plus 0.1–0.9 quantiles | Apache-2.0 | Implemented and certified |
| **P0** | [Toto 2.0 4M](https://huggingface.co/Datadog/Toto-2.0-4m) | Small CPU/edge representative with a scalable probabilistic family | 0.1–0.9 quantiles | Apache-2.0 | Native alternating time/variate attention port and parity fixtures |
| **P0** | [Chronos-2](https://huggingface.co/amazon/chronos-2) | Universal representative for multivariate targets and past/future covariates | Requested quantiles | Apache-2.0 | Contract v2, native group-attention port, and parity fixtures |
| **P1** | [Granite PatchTST-FM R1](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r1) | Reconstruction representative with dense quantiles and simultaneous missing-value imputation | 99 trained quantiles plus imputation | Apache-2.0 | Reconstruction/masking output contract and 260M native port |
| **P1** | [Sundial / Timer 3.0](https://huggingface.co/thuml/sundial-base-128m) | Generative representative supporting arbitrary statistics from forecast samples | Sample paths | Apache-2.0 | Sample-path contract and flow-matching sampler |

### Landscape review 2026-09-23

Read against the catalogue above, one month after the last review. Findings
that change a decision are recorded here; the rest confirm the exclusions
below.

- **TimesFM 3.0** shipped in August 2026 with 330M parameters, native
  multivariate inputs, and past and future covariates. Its source is
  Apache-2.0 but its weights carry a non-commercial licence. `zukzeit` stays
  on the pinned 2.5 checkpoint, whose weights are Apache-2.0, and TimesFM 3.0
  joins the excluded list until its weight terms change.
- **Toto 2.0** is a five-checkpoint family from one recipe: 4m, 22m, 313m,
  1B, and 2.5B. The 22m checkpoint shares the 4m architecture and is the
  natural second Toto row: it needs a configuration record, a manifest, and
  fixtures, not a new port.
- **Chronos-Bolt** ships at 9M, 21M, 48M, and 205M parameters as a T5
  encoder-decoder with a direct multi-quantile head. The Chronos-2 port
  already carries the T5 block conventions, so Bolt is a modest port and the
  fastest CPU option in the family.
- **TiRex-2** is distributed under the NXAI community licence and **Moirai 2**
  for research only, which confirms both exclusions.
- **Benchmarks** on GIFT-Eval and fev-bench place Chronos-2, TimesFM 2.5, and
  TiRex at the top. The `0.1.0` catalogue therefore covers two of the current
  top three.
- **Classification foundation models** are the new family in this space and
  have no R implementation at all. Mantis-8M, MantisV2, and Mantis+ from
  `paris-noah` on the Hub are Apache-2.0, safetensors, and about 8M
  parameters: a ViT-like encoder over patches of a 512-length series that
  returns an embedding for a downstream classifier. MOMENT-1 from AutonLab is
  MIT and adds reconstruction. These need an embedding contract beside the
  forecasting one, not a new engine; see [After `0.1.0`](#after-010).
- **Typed-decision classifiers** such as Typesafe AI's Jev, released on
  2026-09-19, and its open imitation Laya are text and JSON classifiers built
  on encoder language models. They are not time-series models and are outside
  this package; the portfolio RFC records them as a separate candidate.

The priority table gains three P1 rows from this review:

| Priority | Family and canonical checkpoint | Why it matters | Native output | Weight licence | Main blocker |
|---|---|---|---|---|---|
| **P1** | [Toto 2.0 22M](https://huggingface.co/Datadog/Toto-2.0-22m) | Same architecture as the certified 4M; stronger small model | 0.1–0.9 quantiles | Apache-2.0 | Configuration record, manifest, and fixtures |
| **P1** | [Chronos-Bolt small](https://huggingface.co/amazon/chronos-bolt-small) | Fastest CPU model in the family; T5 blocks shared with Chronos-2 | Direct quantiles | Apache-2.0 | Bolt-specific patch embedding and decoder head port |
| **P1** | [Mantis-8M](https://huggingface.co/paris-noah/Mantis-8M) | First classification representative; ~8M parameters, CPU friendly | Embedding vector | Apache-2.0 | Embedding contract and a recipes step |

### Support order is not the same as model rank

Implementation order follows contract and porting dependencies:

1. **TimesFM 2.5** proves the current quantile contract in `0.1.0`.
2. **Toto 2.0 4M** completes the efficient probabilistic slot in `0.1.0`.
3. **Chronos-2** completes `0.1.0` after the grouped-target and covariate
   contract extension.
4. **Granite PatchTST-FM** follows with reconstruction and imputation semantics.
5. **Sundial** follows with a sample-path output contract.

Within a family, `zutsfm` supports architecture-compatible checkpoints through
one implementation; it does not create bespoke code for every size or branch.
One small canonical checkpoint supplies CI fixtures, while larger compatible
variants are smoke-tested outside the normal check path.

### Models deliberately outside the catalogue

- Hosted-only services such as TimeGPT: they are API clients, not local model
  engines.
- TimesFM 3.0: its weights are licensed for non-commercial use only. The 2.5
  checkpoint under Apache-2.0 remains the supported TimesFM generation.
- Typed-decision classifiers such as Jev and Laya: they classify text and
  JSON, not time series, and belong in a separate package if at all.
- Granite TTM is not a current target because Toto fills the small local-model
  slot while preserving probabilistic output.
- TiRex-2 is a permissively licensed alternative to Chronos-2, but supporting
  both does not currently justify a second multivariate/covariate port.
- Moirai 2.0 and TiRex v1 are excluded because their checkpoint terms are not
  MIT or Apache-2.0.
- Older generations when a compatible current generation supersedes them,
  unless users demonstrate a reproducible accuracy or deployment reason.
- Fine-tuned community checkpoints: the registry may load compatible variants,
  but `zutsfm` only certifies upstream base checkpoints.
- Models without immutable downloadable weights, reproducible reference code,
  or sufficiently clear usage terms.

The catalogue is reviewed at each minor release. Popularity alone is not enough:
every supported family still needs immutable revisions, licence metadata,
contract conformance, and independent numerical-parity fixtures.

---

## Stages to `0.1.0`

Stages are sequential release gates, not estimates. A stage is complete only
when its exit gate is executable and green. Stages 8 to 11 were added on
2026-12-25 to move the runtime to zulm, and Stage 7 depends on them, so the
release is hardened on the runtime it ships with. Stages 12 and 13 were added
the same day: the full CI set runs before Stage 7, and a whole-package review
follows it. The stages run in the order of the table below, which is not the
order of their numbers.

The CI tier says what a stage's pull request runs (`ci.md` in
`pedrobtz/r-skills`): `quick` is the default profile, and `full` means the
`full-ci` label and a green full run before merging. Stages 0 to 6 predate
the tiers.

| Stage | Outcome | CI tier | Status |
|---|---|---|---|
| 0 | Establish an honest, reproducible baseline | — | **Implementation complete** |
| 1 | Prove TimesFM feasibility; freeze catalogue and error contracts | — | **Implementation complete** |
| 2 | Build the reference, loader, download API, and handle LRU | — | **Implementation complete** |
| 3 | Implement safe native TimesFM inference | — | **Implementation complete** |
| 4 | Prove all four user-facing workflows | — | **Implementation complete** |
| 5 | Implement and certify Toto 2.0 4M | — | **Implementation complete** |
| 6 | Add contract v2 and implement native Chronos-2 | — | **Complete** (exit gate met 2026-12-25) |
| 8 | Run Toto 2.0 4M on zulm; documents adopt the runtime | quick | **Complete** (2026-12-25) |
| 9 | Run Chronos-2 on zulm | full | **Complete** (2026-12-25) |
| 10 | Run TimesFM 2.5 on zulm with state-tensor decode | full | **Complete** (2026-12-25) |
| 11 | Remove the `torch` runtime | full | **Complete** (2026-12-25) |
| 12 | Run the full CI set and fix what it finds | full | **Complete** (2026-12-25) |
| 7 | Validate all three models and release `0.1.0` | full | **Complete** (2026-12-25, #12) |
| 13 | Review the whole package | full | **Complete** (2026-12-25, #46) |

### Stage 0 — Honest baseline

Make the repository accurately describe what runs before adding more model
code.

Deliverables:

- restore GitHub Actions execution on `main` and record a baseline check;
- preserve the stub as an explicitly non-foundation-model test fixture;
- add failing regression tests for the discovered parsnip and Chronos adapter
  defects before changing those paths;
- remove claims that Chronos-2, TTM, or TimesFM are currently available;
- decide the Chronos scaffold disposition: unregister it for `0.1.0`, or expose
  it only behind an explicit experimental opt-in;
- regenerate `NAMESPACE` from roxygen rather than maintaining it by hand;
- make `cran-comments.md` reflect actual check results.

Exit gate:

- CI runs on `main`, and the status table, README catalogue, tests, and registry
  agree about which models are executable.

Local close-out on 2026-08-13:

- the registry exposes `stub`, `ttm`, and `timesfm`; only the stub executes, and
  it is labelled as a non-foundation-model test fixture;
- Chronos-2 is unregistered and rejected before network or adapter work;
- the README, NEWS, vignettes, tests, and registry agree that no real model is
  supported;
- roxygen generates `NAMESPACE` and `man/` documentation;
- the complete test suite passes, including real parsnip `fit()`/`predict()` and
  fable conversion through the stub;
- local `R CMD check`, with all declared dependencies installed, reports 0
  errors, 0 warnings, and one environmental NOTE because the check host could
  not verify its current time.

The remote exit-gate item closed on 2026-08-14. The work was published and
GitHub Actions ran on `main` for the first time since the billing block. The
first run failed identically on all five configurations — three tests executed
tensors while guarding only on the presence of the torch R package, not the
separately downloaded LibTorch runtime, which CI does not have. With those
guards corrected the run is green on macOS, Windows, and Ubuntu devel, release,
and oldrel-1.

### Stage 1 — TimesFM feasibility, release contract, and catalogue

Prove the hard parts of the selected architecture before committing the release
to a full port, while freezing the smallest truthful public surface it needs.

Deliverables:

- inspect the pinned TimesFM forward graph and enumerate every required R
  `torch` operator, dtype, tensor layout, and checkpoint transformation;
- implement a small vertical spike containing one RMS-normalized transformer
  block, fused-QKV loading, rotary position embeddings, attention, and the
  continuous quantile head shape;
- measure CPU memory and execution viability with representative tensor shapes;
- record a stop/re-scope decision if the required graph cannot be expressed in
  supported R `torch` operations;
- set TimesFM covariate and multivariate capability flags to `FALSE`;
- remove or disable capability fields with no contract channel;
- represent the checkpoint's supported quantile levels explicitly and reject
  unsupported levels before inference;
- validate `h`, quantile levels, contexts, batch sizes, and returned matrix
  shapes at the engine boundary;
- define static registration metadata so a `zuk_models()` catalogue can list
  checkpoint rows without downloading their configs; default to
  `state = "supported"` and accept `state = NULL` for all entries;
- include all identity, capability, cost, cache, and licence columns required by
  [`consumer-api.md`](./consumer-api.md) R1, with supported revisions pinned to
  immutable commit SHAs and quantile levels represented as a list-column;
- attach a required-file manifest to each checkpoint and compute `cached`
  through `hfhub` local-only probes: complete is `TRUE`, known incomplete is
  `FALSE`, and undefined manifest metadata is `NA`; catalogue calls never use
  the network;
- distinguish `supported`, `experimental`, and `scaffold` states internally;
  only `supported` models appear in user-facing catalogue examples;
- give every abort a leaf class and exactly one policy parent from
  `zuk_error_recoverable`, `zuk_error_external`, or `zuk_error_internal`
  ([`consumer-api.md`](./consumer-api.md) R2), with structured fields for
  programmatic handling and no requirement to parse message text;
- document checkpoint provenance, revision pinning, cache location, download
  size messaging, and weight licence behaviour.

Exit gate:

- the operator spike executes on CPU without Python, its output shape is
  verified against the reference block; offline catalogue tests cover supported
  filtering and complete/incomplete manifests; and condition tests verify class
  inheritance and fields for every error family. Unsupported capabilities and
  non-supported architectures fail before download or tensor execution.

Local close-out on 2026-08-13:

- the pinned official TimesFM source graph and safetensors header are recorded
  in [`timesfm-feasibility.md`](./timesfm-feasibility.md), including every hard
  operator, float32 layout, fused-QKV mapping, and remaining decode risk;
- the reduced R `torch` block matches the pinned official PyTorch embeddings
  and continuous-head output below `1e-5`, and rejects an incompatible fused
  QKV layout. The tolerance is set by float32 accumulation rather than by the
  port: at these magnitudes one ulp is about `1.2e-7`, and reassociation across
  LibTorch builds moves the result by tens of ulps, while any structural error
  moves it by `1e-1` or more. An earlier `1e-6` threshold was recorded on one
  host and did not survive a rebuild;
- the exact-width CPU spike runs a 512-patch, 1280-dimensional block plus the
  1024-by-10 continuous head in 0.133 seconds on the recorded test host, with
  about 303 MB RSS above the R/LibTorch baseline; the decision is **go**;
- contract v1 disables declarations with no execution channel, records exact
  trained quantiles and horizon limits, and validates requests plus returned
  matrices at the engine boundary;
- `zuk_models()` is static and offline, defaults to supported checkpoints,
  exposes the complete consumer column contract, and distinguishes complete,
  incomplete, and undefined local manifests without network access;
- all seven error leaves inherit from `zuk_error` and exactly one policy
  parent, with fields covered by deterministic tests;
- TimesFM, TTM, and Chronos-2 fail before download because none has reached the
  supported state; the user-facing catalogue default is therefore empty;
- the complete test suite passes and a built-package `R CMD check`, including
  vignettes, reports 0 errors, 0 warnings, and 0 notes.

Published; GitHub Actions is green on `main` across all five configurations.

### Stage 2 — TimesFM reference and loading pipeline

Define correctness first, then implement against it.

Deliverables:

- pin one concrete `google/timesfm-2.5-200m-pytorch` checkpoint commit and one
  compatible upstream source commit;
- add a reproducible Python fixture-generation script with locked package and
  model revisions;
- commit small fixtures covering at least:
  - a typical context and horizon;
  - a short context;
  - context truncation at the declared maximum;
  - multiple series/batch agreement;
- capture the real `config.json`, safetensors file layout, tensor keys, shapes,
  and dtypes needed by the R loader;
- implement download/cache resolution and safetensors state-dict loading;
- implement `zuk_download()` as an explicit manifest prefetch that reports
  expected size and never constructs a module;
- memoise the *constructed* model handle through
  `zuk_pretrained(..., reuse = TRUE)`, not only the downloaded weights
  ([`consumer-api.md`](./consumer-api.md) R3). `zuk_parsnip_fit()` calls
  `zuk_pretrained()` on every fit, so a `tune_grid()` over 5 resamples and 3
  context lengths currently reloads the checkpoint 15 times;
- use an R-session LRU bounded by `options(zuk.max_loaded_models = 1L)`;
  include model ID, resolved revision SHA, resolved device, and all
  load-affecting options in its key;
- implement `zuk_cache_status()` for separate disk/resident state and
  `zuk_unload()` for resident handles; leave disk deletion to `hfhub`;
- test cache hits and actionable failures for missing, corrupt, or incompatible
  checkpoint files without requiring network access in CI;
- verify that repeated loads reuse an identical handle, a second key evicts the
  first under the default bound, device keys remain distinct, `reuse = FALSE`
  bypasses reuse, and prefetch does not construct a module.

Exit gate:

- a test can resolve the pinned checkpoint metadata and load its tensors into a
  named R state dict; lifecycle tests prove explicit prefetch and bounded reuse;
  and fixture generation is reproducible independently.

Local close-out on 2026-08-13:

- `.agents/generate-timesfm-reference.py` imports the exact source commit and
  uses a locked NumPy/PyTorch/Hugging Face/safetensors environment. Regenerating
  reproduces the `.f32` inputs byte-identically, but **not** the expected
  outputs: on 2026-08-14 a rerun under the same pinned environment on a
  different machine moved them by up to 2 float32 ulps (`1.53e-05` absolute,
  `1.36e-07` relative). The reference implementation is not bit-reproducible
  across CPU architectures, which is why parity is asserted against an
  `atol`/`rtol` budget rather than exact equality;
- five compact golden fixtures record the official forecast flags and outputs
  for typical, three-value short-context, 16,270-value truncation, mixed-sign,
  and two-series batch/loop cases; the largest observed reference batch/loop
  difference is `1.52587890625e-05`, inside the fixture budget of
  `atol = 1e-4, rtol = 1e-5`;
- the pinned `config.json` is captured and `timesfm_expected_state_spec()`
  enumerates all 232 tensor names, float32 dtypes, shapes, and 231,289,280
  parameters without embedding the checkpoint in the repository;
- the real 925,181,104-byte safetensors file resolves from the immutable Hub
  revision, passes the exact header check, and loads into a complete named R
  `torch` state dict in about 5.3 seconds on the recorded host; the measured
  maximum RSS was about 1.40 GB;
- `zuk_download()` performs explicit manifest prefetch without model
  construction, reports expected size when progress is enabled, validates file
  presence/size, and maps environmental failures to `zuk_error_download`;
- `zuk_pretrained()` now resolves immutable revisions and devices, validates
  configs/state dicts, and reuses constructed handles through a bounded
  option/device-aware R-session LRU; non-supported states and unregistered
  architectures still fail before download;
- `zuk_cache_status()` separates Hub disk presence from resident state, and
  `zuk_unload()` releases matching strong references without deleting Hub
  files;
- deterministic tests cover reuse, eviction, distinct option/device keys,
  `reuse = FALSE`, the zero-sized cache, filtered unload, prefetch without
  construction, missing/corrupt/incompatible files, and pre-download failures;
- the complete test suite passes, the opt-in real-checkpoint state-dict test
  passes locally, and built-package `R CMD check` including vignettes reports
  0 errors, 0 warnings, and 0 notes.

TimesFM remains `scaffold`: fixture availability and state-dict loading do not
constitute native inference or numerical parity. The remote CI result remains
pending until these local changes are published.

### Stage 3 — Native TimesFM inference

Implement the first real architecture in native R `torch`.

Deliverables:

- implement TimesFM normalization, patching, padding, and output transforms
  required by the pinned checkpoint;
- implement the TimesFM `nn_module` from checkpoint configuration;
- implement and test the safetensors-to-module weight map;
- implement single-series `predict_fn` and vectorized `predict_batch_fn`;
- run modules in evaluation mode with gradients disabled;
- guarantee identical output for repeated calls with the same checkpoint,
  inputs, arguments, and device;
- keep normal inference silent and route explicit progress through a
  suppressible mechanism rather than `cat()`, `print()`, or unconditional
  messages;
- check for user interrupts between batches, run cleanup on exit, do not wrap
  interrupts as model errors, and never return a partial `zuk_forecast`;
- normalize device and dtype handling, with CPU as the required baseline;
- handle short contexts, missing values, truncation, and horizons larger than a
  single model output block explicitly;
- add diagnostic errors for unsupported checkpoint variants or tensor shapes.

Exit gate:

- TimesFM passes both independent gates:
  1. `zuk_check_architecture(timesfm_constructor)`; and
  2. every committed numerical-parity fixture on CPU within tolerance;
- repeated-inference tests are identical and silent, and a simulated interrupt
  leaves no partial result or stale execution state.

No architecture is called supported until both gates pass.

Local close-out on 2026-08-13:

- the pinned 232-tensor checkpoint maps exactly onto a native 20-layer R
  `torch` module; meta-device construction lets the module adopt safetensors
  storage without retaining a second CPU state-dict copy;
- preprocessing and decode implement left padding, cumulative per-patch
  reversible normalization, causal rotary attention, cached 128-value
  autoregressive blocks, the 1,024-value continuous quantile head, flip
  invariance, non-negativity inference, and crossing repair;
- single and vectorized batch paths pass the typical, three-value short,
  16,256-value truncation, and two-series fixtures on CPU within the recorded
  `atol = 1e-4, rtol = 1e-5` budget, the measured worst case being `3.05e-05`
  absolute and `7.33e-07` relative (4 to 12 float32 ulps); exact float32 inputs
  are committed beside the JSON outputs;
- requested quantile levels are reconciled to the checkpoint's trained levels at
  the engine boundary, so the two spellings of `0.1 … 0.9` in circulation — the
  catalogue's `seq()` and `config.json`'s literals, which differ at `0.3` and
  `0.7` — both select the correct output channels;
- context truncation is per series and horizon-aware, so a forecast carries no
  structural dependence on the batch it was grouped into. Bit-exact independence
  is not claimed and is not achievable: the batch dimension changes the shapes
  BLAS reduces over, which moved results by 2 float32 ulps on Linux x86 while
  being exact on arm64. The tests assert agreement within the float32 budget,
  which a genuine regression to batch-wide truncation exceeds by four orders of
  magnitude;
- `zuk_check_architecture()` passes all ten applicable checks against the real
  handle; repeated inference is bit-identical and silent;
- unsupported config variants, missing or mismatched tensors, and device/handle
  mismatches fail diagnostically before inference;
- engine batches and autoregressive blocks place explicit interrupt boundaries,
  do not wrap interrupt conditions, and never assemble or return a partial
  forecast. R delivers the interrupt at those boundaries; a single `torch` call
  remains uninterruptible, so the guarantee is where the boundaries sit, not
  that inference polls for them;
- the default deterministic suite passes 324 tests with only explicit optional
  integration skips; the real-checkpoint parity and state-dict suite passes
  locally, with a measured maximum RSS of about 2.53 GB for the combined run.

TimesFM is now `supported` in the offline catalogue. Stage 4 owns proof of the
four public user workflows and remains necessary before the release is closed.

### Stage 4 — User-facing workflows

Prove that the native model works through the package surfaces users will
actually call.

Deliverables:

- plain-R single-series and panel inference with stable row and key ordering;
- a complete `zuk_forecast` with point and quantile columns;
- end-to-end fabletools conversion and accuracy test;
- implement `TSFM(formula, model_id, revision = NULL,
  quantile_levels = NULL, device = NULL, ...)` with
  `fabletools::new_model_class()` and `fabletools::new_model_definition()`,
  zero-shot context binding, and a
  `forecast.model_tsfm()` method returning `distributional` output;
- test `fabletools::model(TSFM(...))` end to end with the stub and add a slower
  opt-in TimesFM smoke test;
- document that `TSFM()` operates per key and reuses the resident handle, while
  `forecast(model, panel, h) |> as_fable()` remains the batched path;
- export or otherwise correctly register the parsnip fit bridge;
- add a real `parsnip::fit()` and `predict()` integration test using the stub,
  plus a slower opt-in smoke test using TimesFM;
- ensure adapters preserve model ID, revision, target, index, key, and quantile
  metadata;
- ensure a clean core installation works when adapter packages are absent;
- write one short zero-shot TimesFM vignette that uses the same public API shown
  in the README.

Exit gate:

- the four required user journeys in the `0.1.0` goal pass in clean-session
  tests, and the public example can be reproduced from a fresh cache.

Local close-out on 2026-08-13:

- `TSFM()` is a `fabletools` model definition built on `new_model_class()` and
  `new_model_definition()`, with `forecast.model_tsfm()` returning
  `distributional` output, `model_sum()` registered lazily onto fabletools, and
  `fitted()`/`residuals()` reporting `NA` because a zero-shot model has no
  in-sample fit;
- fabletools trains per key, so `TSFM()` reuses one constructed handle across
  every key; a test asserts all keys share the identical handle under the
  default one-entry LRU;
- all four required journeys pass against the real pinned checkpoint in
  `test-smoke-timesfm.R`: plain-R panel inference with stable key and row
  ordering, batched `as_fable()`, composed `TSFM()`, and `parsnip::fit()` plus
  `predict()`. The composed and batched routes are asserted to carry identical
  predictive distributions;
- `fabletools::as_fable()` was dropping `.mean`, producing a fable whose point
  forecast was silently `NULL`; the column is now retained and equals the
  engine's exact median;
- `.mean` semantics differ by route because fabletools derives it from the
  distribution. Documented in `?TSFM`, the README, and the vignette, with
  `median()` as the route-independent point forecast;
- `vignette("timesfm-zero-shot")` walks the whole public surface with outputs
  generated from the real checkpoint, and evaluates no chunks during checks;
- the deterministic suite covers the stub-backed `TSFM()` workflow, and a
  built-package `R CMD check` including vignettes reports 0/0/0.

The completed TimesFM path is the baseline for the two remaining model stages.

### Stage 5 — Efficient probabilistic model: Toto 2.0 4M

Add the small deployment representative without weakening the support bar.

Deliverables:

- pin the official Toto 2.0 source and 4M checkpoint revisions, required-file
  manifest, licence, configuration, tensor layout, and download size;
- verify every required operator and the checkpoint-to-module mapping in
  R/`torch` before committing the full port;
- generate independent golden fixtures for short and typical contexts,
  horizon variation, multiple series, and batch/loop agreement;
- implement native preprocessing, alternating time/variate attention, quantile
  decoding, state-dict loading, and single/batch execution;
- integrate the model with explicit download, resident-handle reuse, cache
  status, unload, structured errors, and device resolution;
- exercise plain R, batched `as_fable()`, `TSFM()`, and parsnip paths against
  the real 4M checkpoint;
- advertise only capabilities demonstrated by fixtures and public API tests;
  larger Toto checkpoints remain experimental until smoke-tested.

Exit gate:

- Toto 2.0 4M passes architecture conformance and pinned CPU numerical parity,
  all four user surfaces, deterministic/quiet/interrupt tests, and becomes a
  `supported` catalogue row.

Close-out on 2026-09-04:

- `R/arch-toto.R`, `R/toto-module.R`, `R/toto-inference.R`, and
  `R/toto-state.R` implement the native port; the trained context length of
  4,096 is recovered from the stored `residual_attn_ratio` rather than assumed,
  and configuration validation checks the flags that change the arithmetic
  without changing any shape;
- `max_horizon` is declared as 768 because upstream chunks longer horizons
  through a median feedback loop that the port deliberately does not
  implement; longer requests are refused rather than decoded outside the
  certified path;
- six committed fixtures each reach a branch the others do not, including the
  negative branch of the inverse sinh, the causal scaler's minimum-scale clamp,
  and a two-length batch that upstream cannot batch; worst parity headroom is
  10.8 percent of the `atol`/`rtol` budget on the short-context case;
- running the gate against a real checkpoint exposed that batch/loop agreement
  had been asserted with a bare `1e-8` tolerance that no float32 checkpoint
  can meet; the gate now uses the same `atol + rtol * |loop|` criterion as the
  parity fixtures;
- `Datadog/Toto-2.0-4m` is a `supported` catalogue row; the 16 MB checkpoint
  now backs a parity job on every push and pull request.

### Stage 6 — Universal inputs and native Chronos-2

Extend the engine for the multivariate/covariate representative while keeping
contract-v1 callers source-compatible.

Deliverables:

- freeze contract v2 in the architecture and consumer documentation, including
  grouped targets, past covariates, future-known covariates, alignment rules,
  missingness, shapes, and structured capability failures;
- keep contract-v1 TimesFM and Toto handles executable without dummy covariate
  arguments or adapter changes;
- pin the official Chronos-2 source and checkpoint revisions, Safetensors
  manifest, licence, configuration, tensor layout, and download size;
- generate independent fixtures covering univariate, multivariate, past-only
  covariate, future-known covariate, and panel/batch cases;
- implement the native encoder, group attention, preprocessing, state-dict
  mapping, requested-quantile head, and contract-v2 single/batch execution;
- extend plain-R inputs and the optional adapters only as required to express
  the richer contract, documenting any route that cannot preserve batching;
- retain early rejection of Chronos-2 until both support gates and the
  end-to-end consumer tests pass.

Exit gate:

- Chronos-2 passes contract-v2 conformance and pinned CPU numerical parity for
  every required input mode, all applicable user surfaces, lifecycle and
  interruption tests, and becomes a `supported` catalogue row without
  regressing contract-v1 models.

Close-out on 2026-09-05:

- contract v2 is frozen in [`contract-v2.md`](./contract-v2.md) and shipped in
  the engine as grouped inputs; contract-v1 TimesFM and Toto handles run
  unchanged without synthetic covariate arguments;
- `R/arch-chronos2.R`, `R/chronos2-module.R`, `R/chronos2-inference.R`, and
  `R/chronos2-state.R` implement the native encoder, group attention, and
  requested-quantile head; the capability record declares `multivariate`,
  `past_covariates`, and `future_covariates` as `TRUE` because each has an
  executable, fixture-backed path;
- seven committed fixtures cover the contract as well as the arithmetic: the
  future-covariate case also flips the known future and asserts the forecast
  moves, and the independent-batch case asserts that distinct groups cannot
  leak; worst parity headroom is 4.0 percent of budget on the long-horizon
  case;
- the pre-port rejection of Chronos-2 identifiers is lifted and
  `amazon/chronos-2` is a `supported` catalogue row;
- suites: 612 pass by default, 787 under `ZUK_RUN_CHECKPOINT_TEST=true`;
  `R CMD check --as-cran` reports 0 errors, 0 warnings, and 2 notes.

Correction on 2026-12-25: that close-out did not meet the exit gate. None of
the seven fixtures covered a multivariate task or a past-only covariate, both
named in the deliverables (#11). The gate is met now:

- `generate-chronos2-reference.py` gains `multivariate` (two targets of
  unequal length in one task), `past_covariate` (a target plus a covariate
  with no future), `long_context` (8192 points) and `context_truncation`
  (8300 points); the seven earlier fixtures regenerate JSON-identically;
- `autogluon/chronos-2-small` at `ddec0131`, the model pedrobtz/Strom uses, is
  a second `supported` row of the architecture. Its `config.json` differs
  from `amazon/chronos-2`'s only in width, depth, head count and quantile
  grid, so the port accepts exactly those two configurations and refuses
  hybrids. It has its own eleven fixtures;
- the parity test requires every case for each checkpoint. Contract tests
  check that a second target and a past covariate each change the forecast by
  more than 100 times the parity budget, and that the consumer's route through
  `zuk_pretrained()` and `forecast()` matches the reference. The worst parity
  headroom is 4.0 percent of budget (`long_horizon`, base);
- the requirements files now pin the environment the fixtures record. They
  had numpy 2.3.5 where the fixtures say 2.5.2, and neither could be
  installed as written.

### Stage 8 — Toto 2.0 4M on zulm; documents adopt the runtime

Prove the zulm path on the smallest release model, and make the documents
say what the runtime is.

Deliverables:

- port Toto's network to a zulm graph (`R/toto-zulm.R`): a `zl_params()`
  store filled by name, with the fused attention input split into query,
  key and value, and one graph per batch shape cached by
  `zl_graph_cache()`. The causal scaler, `asinh`, patching, the attention
  mask, the next-patch alignment, the inverse transform and the quantile
  sort stay on R doubles;
- read Toto's weights with `zulm::zl_safetensors_read()` and resolve its
  device to the CPU, so a Toto handle needs no LibTorch at any step;
- add `zulm` to `Imports`, with `Remotes: pedrobtz/zulm, pedrobtz/zurand`
  until both are on CRAN; keep `torch` in `Imports` for TimesFM and
  Chronos-2;
- a `parity-zulm` job in `models.yaml` that replays the Toto fixtures on
  every OS without LibTorch;
- record D33 above, add Stages 8 to 11, and make the roadmap, `plan.md` and
  `consumer-api.md` say zulm, and that `device` is CPU-only until zulm has
  a GPU backend.

Exit gate:

- Toto's six parity fixtures pass on zulm on every CI leg from `main`; the
  stage table lists Stages 8 to 11; no maintained document describes `torch`
  as the package's runtime.

**CI.** `quick`: `zutsfm` has no compiled code of its own. Quick pull
requests replay Toto's fixtures on zulm on Linux (`parity-small`); the
stage's pull request also dispatches `models.yaml` once so that
`parity-zulm` is seen green on macOS, Windows and Linux before merging.

**Tests.**

| Behaviour | Oracle | File |
|---|---|---|
| Toto on zulm matches the reference on all six fixtures | pinned official Toto outputs | `test-parity-toto.R` |
| Padded unequal-length batch reproduces per-series results | per-series reference outputs | `test-parity-toto.R` |
| `zuk_pretrained()` and `forecast()` reproduce the reference, on the CPU under `device = "auto"` | the `typical` fixture | `test-parity-toto.R` |
| zulm agrees with the torch module on unit-scale random weights | the torch port, certified in Stage 5 | `test-toto-synthetic.R` |
| Ports on zulm resolve to the CPU and load without torch | the specified rule: CPU, a fallback warning, classed errors | `test-runtime.R` |

Close-out on 2026-12-25:

- the October branch `zulm-runtime` was recreated on `main` as
  `stage-8-toto-zulm`, keeping its port commit, and it passes against
  zulm 0.1.0 from r-universe. The worst parity headroom is 7.9 percent of
  budget (`mixed_sign`), against 10.8 percent for the torch port
  (`short_context`);
- running it through `zuk_pretrained()` found that the branch built an
  unusable handle on any machine where `torch` reports an accelerator:
  `device = "auto"` resolved to MPS, the handle ran on the CPU, and every
  forecast was refused as a device mismatch. `R/runtime.R` now resolves a
  zulm port's device to the CPU and reads its weights with zulm;
- the Windows leg of `parity-zulm` found that `zuk_download()` refused
  every checkpoint on Windows (#41): hfhub's snapshot files are symlinks,
  and there `file.info()` sizes the link, not the blob. The size check now
  measures the resolved path;
- the torch Toto module stays until Stage 11, as the oracle of the
  cross-runtime test and the source of the synthetic weights' shapes.

### Stage 9 — Chronos-2 on zulm

Port the Chronos-2 forward pass, a 119M-parameter T5 encoder with group
attention (478 MB), from `torch` to zulm, following the shape of
`R/toto-zulm.R`. Both pinned checkpoints run through it, the 28M
`autogluon/chronos-2-small` that pedrobtz/Strom uses among them.

Deliverables:

- map each operation onto one zulm builder: the T5 layer norm is
  `zl_rms_norm()` times a weight, the feed-forward is ReLU, rotary uses the
  split-half mode, attention is unscaled (T5), so `scale = 1`, and the group
  mask is an additive input built in R, as Toto's causal mask is;
- keep on R doubles (zulm D39): patching, the reversible normalisation and
  its inverse, group construction from the contract v2 inputs,
  quantile-channel selection and crossing repair;
- add `chronos2` to the zulm ports in `R/runtime.R`, and delete the torch
  module (about 440 lines) in the same pull request.

Exit gate:

- every Chronos-2 parity fixture, for both checkpoints and every input mode,
  passes on zulm within the documented tolerance on every leg that runs
  them; conformance passes; the consumer's route (Strom's call) matches the
  reference; the torch module is gone.

**CI.** `full`: Chronos-2's parity replays only in the full profile's
`parity` job, which downloads both checkpoints (590 MB), so a quick run
would not see the port compute anything.

**Tests.**

| Behaviour | Oracle | File |
|---|---|---|
| Both checkpoints match the reference on every input mode | pinned official Chronos-2 outputs | `test-parity-chronos2.R` |
| Strom's call through `zuk_pretrained()` and `forecast()` | the small checkpoint's `long_context` fixture | `test-parity-chronos2.R` |
| Distinct groups do not leak; a second target and a past covariate move the forecast | the independent-batch fixture; 100 times the parity budget | `test-parity-chronos2.R` |
| Contract v2 conformance | `zuk_check_architecture()` | `test-parity-chronos2.R` |

Close-out on 2026-12-25:

- `R/chronos2-zulm.R` holds the network as one zulm graph per input
  shape; `R/chronos2-module.R` and `R/chronos2-inference.R`, the torch
  port, are deleted. The group pass projects in the time layout and then
  swaps the heads' sequence and batch axes, because projecting after the
  swap made each time step a matrix-vector product and cost 20 percent of
  the call;
- both masks use the reference's most negative float32, not `-Inf`, so a
  group-pass query whose keys are all masked (a padded step that no row of
  its task observes) averages as the reference does;
- all 22 fixtures pass on zulm. The worst parity headroom is 9.6 percent of
  budget (`amazon/chronos-2`, `long_horizon`), against 4.0 percent for the
  torch port on the same fixture; for the small checkpoint it is 8.6
  percent, also `long_horizon`;
- Strom's call (`autogluon/chronos-2-small`, 8192 values, 72 hourly
  steps, three quantiles) takes 0.82 s of CPU on zulm at its default of one
  thread on an Apple M1, against 0.19 s for `torch` at one thread: 4.4
  times slower. The cause is the f32 product: on this machine LibTorch's
  goes through Accelerate at 557 GFLOP/s where ggml's NEON kernel reaches
  50, a gap zulm's design (§7.7) accepts for `0.1.0`. On AVX2 zulm
  measured TimesFM's block at parity with `torch` (its Stage 13). With
  `zulm::zl_threads(4)` the call takes 0.46 s.

### Stage 10 — TimesFM 2.5 on zulm with state-tensor decode

Port TimesFM 2.5 (231M parameters, 925 MB) from `torch` to zulm. It is the
hardest of the three, because the torch port's decode loop concatenates a
growing key-value cache.

Deliverables:

- one encode graph, plus one decode graph per 128-value block. The cache is
  a pair of fixed-capacity state tensors per layer (`zl_state()`), written
  under a mask with `zl_state_write()` (zulm D34). Read a state through the
  write's return value, never through a plain `zl_param_tensor()` handle,
  whose order zulm does not define (zulm#106);
- rotary in the split-half mode (`mode = "half"`), as the torch port
  (`R/timesfm-module.R`) and zulm's design §1.2 have it; the per-dimension
  attention scale stays a learned weight multiplied in;
- graphs build once per shape through `zl_graph_cache()`. zulm measured 21
  to 31 ms per build against its 5 ms target, so measure the first-call
  cost against the block count of the longest supported horizon and record
  it here;
- keep on R doubles (zulm D39): patching, the input and output scalers, the
  decode loop and its stopping rule, quantile-channel selection;
- add `timesfm` to the zulm ports, and delete the torch module (about 650
  lines) in the same pull request.

If this stage drags, `0.1.0` may ship with Toto and Chronos-2 alone and
TimesFM in `0.2.0` (#4), but only after a recorded change to the acceptance
criteria above.

Exit gate:

- TimesFM's parity fixtures pass on zulm within tolerance on every leg that
  runs them; batch and loop agree; conformance passes; the first-call cost
  is recorded; the torch module is gone.

**CI.** `full`: TimesFM's parity replays only in the full profile's `parity`
job (925 MB).

**Tests.**

| Behaviour | Oracle | File |
|---|---|---|
| TimesFM matches the reference on every fixture, truncation and multi-block decode included | pinned official TimesFM outputs | `test-parity-timesfm.R` |
| The real checkpoint conforms, batch and loop included | `zuk_check_architecture()` | `test-parity-timesfm.R` |
| Batch and loop agree, multi-block decode stays well formed, on reduced random weights | `predict_fn` on each series; sign-flip antisymmetry | `test-timesfm-synthetic.R` |

Close-out on 2026-12-25:

- `R/timesfm-zulm.R` holds the network as zulm graphs, one per input
  shape; `R/timesfm-module.R`, the torch module, is deleted, and
  `R/timesfm-inference.R` keeps only what runs on R doubles. A call builds
  one encode graph and one decode graph, not one per block: every decode
  step of a call has the same shape, since its mask spans the call's whole
  cache;
- the key-value cache is two state tensors per layer of 512 rows, the
  checkpoint's position budget in patches: 105 MB in f32, declared on the
  first decode, so a handle that forecasts only one block never holds it.
  A call lays its series out in consecutive blocks of rows, and its encode
  writes every row it will read, the decode's slots as zeros, so nothing a
  previous call left is read: poisoning the cache with NaN between calls
  changes nothing. Decode steps read the cache through `zl_state_write()`'s
  return. Reading the plain handle instead passes every test on zulm 0.1.0,
  because today the handle reads after the write, an order zulm#106 leaves
  undefined;
- series decode in groups that need the same number of decode steps, so a
  group's padded context fits its own position budget and leaves room in
  the cache. Sharing a batch with a long horizon would otherwise have
  padded a short horizon's long context past the cache;
- the masks use the most negative float32, as in Stage 9, so a series with
  a whole patch of padding stays finite. The reference returns NaN for that
  case, so no fixture can pin it; a test compares it padded and alone;
- two fixtures now run past one block: `long_horizon` decodes 1024 steps
  (the longest horizon the quantile head supports, eight blocks) and
  `decode_batch` 300 steps for two series together. Their reference ran in
  float64, because each decoded block feeds back the previous block's
  rounding: in float32 the reference's own 1024-step output sits 1.4
  budgets from its float64 output, and the torch port used 2.0 budgets
  against that float32 output;
- all seven fixtures pass on zulm. The worst headroom is 16.8 percent of
  budget (`long_horizon`), against 68.7 percent for the torch port on the
  same fixture; on the five earlier fixtures it is 5.3 percent
  (`batch_agreement`), against 5.6 percent for torch;
- CPU seconds on an Apple M1, one thread for both runtimes, three
  quantiles, warm handle:

  | Call | `torch` | zulm | zulm / `torch` |
  |---|---|---|---|
  | Load | 0.73 | 2.03 | 2.8 |
  | 1024 values, `h = 24` | 0.32 | 0.34 | 1.07 |
  | 16256 values, `h = 128` | 2.83 | 5.73 | 2.0 |
  | 2048 values, `h = 1024` | 2.52 | 1.23 | 0.49 |
  | 15360 values, `h = 1024` | 4.95 | 6.83 | 1.4 |

  The single-block calls pay the f32 product gap measured in Stage 9. The
  1024-step decode is twice as fast as the torch port's, which
  concatenated a growing cache at each step. With `zulm::zl_threads(4)`
  the four calls take 0.12, 2.24, 0.50 and 2.81 s of elapsed time;
- the first-call cost, the graphs built on a handle's first call of a
  shape, is 63 ms for a single block (1024 values, `h = 24`) and 118 ms at
  the longest supported horizon (2048 values, `h = 1024`, eight blocks),
  which also allocates the cache;
- a handle refuses a horizon past 1024, the length of the quantile head,
  with a classed capability error, as the reference and the engine's
  pre-flight check do. Called directly it used to fail with an
  out-of-bounds subscript;
- the synthetic tests build their weights without `torch`, so they run on
  every R CMD check leg, which is TimesFM's half of a Stage 11 deliverable.

### Stage 11 — Remove the `torch` runtime

Remove `torch` once Stages 8 to 10 are merged.

Deliverables:

- `torch` and `safetensors` leave `Imports`; the loader in `R/lifecycle.R`
  goes through `zl_load_safetensors()` or `zl_safetensors_read()`, and
  `R/runtime.R` goes;
- `device` resolves to the CPU alone: retire `zuk_set_device()` and the CUDA
  and MPS branches of the conformance harness, and update the contract
  documents and the device regex;
- delete Toto's torch module, and build the Toto synthetic weights without
  `torch` (TimesFM's have been since Stage 10), so their structural tests
  run on every R CMD check leg;
- CI: no leg installs LibTorch, and all three parity jobs run on zulm;
  `parity-zulm` folds into them;
- `.github/dependabot.yml` and the requirements files keep the PyTorch pin,
  since the parity fixtures are still generated from the official
  implementations (#13 is unaffected); `Remotes:` stays until zulm and
  zurand are on CRAN, and removing it is Stage 7's;
- file two asks in `pedrobtz/zulm`: a function that rounds R doubles to
  single precision (the Toto port emulates it with a `writeBin()` round
  trip), and exact comparison for synthetic parity fixtures, which zulm's
  bit identity per ISA variant allows.

Exit gate:

- `R CMD check --as-cran` is clean with no `torch` on any leg; `DESCRIPTION`
  names neither `torch` nor `safetensors`; the
  [parity without a checkpoint](#testing-infrastructure--parity-without-a-checkpoint)
  section gates on zulm alone.

**CI.** `full`: the change reaches every leg, since LibTorch leaves CI and
`models.yaml` is restructured.

**Tests.**

| Behaviour | Oracle | File |
|---|---|---|
| The suite passes with no `torch` installed | R CMD check on every leg | all |
| Every device request resolves to the CPU | the specified rule | `test-device.R` |
| Missing, corrupt and mismatched checkpoints still fail as before | the existing classed errors | `test-state-dict.R`, `test-lifecycle.R` |
| Structural invariants run on every leg | determinism, batch/loop agreement, masking | `test-toto-synthetic.R`, `test-timesfm-synthetic.R` |
| zulm's Toto graph matches the torch module on synthetic weights | the torch module's output, frozen as a fixture | `test-toto-synthetic.R` |

Close-out on 2026-12-25:

- `torch` and `safetensors` left `Imports`. The loader reads every
  checkpoint with `zulm::zl_safetensors_read()`; `R/runtime.R`,
  `R/toto-module.R`, `R/toto-inference.R` and the TimesFM feasibility
  spike (`R/timesfm-feasibility.R`, with its test) are deleted, and no file
  in `R/` names `torch` but in comments about the PyTorch reference's
  layout;
- `device` accepts `NULL`, `"auto"` and `"cpu"` and resolves to the CPU. A
  GPU request (`"cuda"`, `"cuda:N"`, `"mps"`) is a recoverable
  `zuk_error_device` raised before any download, where Stages 8 to 10 fell
  back to the CPU with a warning: a request no backend can serve fails
  before inference, as the honest-scope criterion asks. The device regex is
  `^(auto|cpu)$`. `zuk_set_device()` is removed; `options(zuk.device = )`
  remains;
- Toto's synthetic weights are drawn from the configuration's shapes, with
  no module, so its structural tests run on every R CMD check leg and in
  coverage. The cross-runtime test, which compared the zulm graph with the
  torch module, now compares it with the module's output frozen in
  `fixtures/toto/synthetic/cross_runtime.json` before the module was
  deleted. The port uses 0.6 percent of the budget; scaling one weight
  tensor by 1.01 fails by 8.6 to 28 budgets;
- `models.yaml` lost its `libtorch` job and every LibTorch install.
  `parity-zulm` folded into `parity`, which now runs the whole
  checkpoint-gated suite on macOS, Windows and Linux (release and
  oldrel-1) and asserts that `torch` is neither installed nor loaded. The
  `cache-version: no-libtorch` workaround became `no-torch` on both parity
  jobs: a changed lockfile restores the newest library cache with the same
  OS and R prefix, and every cache from before this stage holds `torch`,
  which the first run found installed on every leg;
- both asks are filed in `pedrobtz/zulm`: rounding doubles to single
  precision (zulm#118), and exact comparison for synthetic parity fixtures
  (zulm#119).

### Stage 12 — Full CI

Run the full CI set on `main` and fix what it finds, before Stage 7 hardens
the release.

Deliverables:

- dispatch the full profile of `R-CMD-check`, `models` and `coverage` on
  `main`, and read every leg;
- decide whether a CRAN check would hit the vignette failure under
  `_R_CHECK_DEPENDS_ONLY_=true` that Stage 11 noted (`rmarkdown` is a
  `Suggests`), and fix it if so;
- open an issue for each failure and fix it in this stage.

Exit gate:

- the three workflows are green in the full profile, and every finding is
  fixed or recorded here.

**CI.** `full`: this stage is the full set.

**Tests.** None added: no run failed.

Close-out on 2026-12-25, with `main` at `a060ebb`:

- [`R-CMD-check` 51824207812](https://github.com/pedrobtz/zutsfm/actions/runs/51824207812)
  passed with `Status: OK` on Ubuntu R-release and oldrel-1, macOS, Windows
  and the `clang23`, `ubuntu-clang` and `ubuntu-gcc16` containers. The
  runner legs report 708 passes and 32 skips: 30 checkpoint tests, the TTM
  fixture test, and the generator pin test, which reads `.agents/` and so
  cannot run from a built package (it runs in `models`);
- [`models` 51824212571](https://github.com/pedrobtz/zutsfm/actions/runs/51824212571)
  passed: the Toto replay, and the checkpoint-gated suite on macOS, Windows
  and Ubuntu R-release and oldrel-1, each with 1079 passes and one skip (TTM);
- [`coverage` 51824354031](https://github.com/pedrobtz/zutsfm/actions/runs/51824354031)
  passed, at 74.8 percent;
- `nosuggests` and `nold` did not run, since the `R-CMD-check` caller turns
  neither on, and there is no valgrind leg: the package has no compiled code.
  A local `R CMD check --as-cran` with `_R_CHECK_DEPENDS_ONLY_=true` passes
  its examples and tests with the Suggests hidden;
- **a CRAN check does not hit the vignette failure.** In a check where
  neither `CI` nor `NOT_CRAN` is `true`, as on CRAN, knitr 1.51 writes a stub
  ("The vignette could not be built because rmarkdown is not available")
  instead of failing, and the rebuild is `OK`. With `CI=true` the same check
  is an ERROR for all four vignettes, which is what Stage 11 saw. Nothing
  changed here. *Writing R Extensions* does ask for `rmarkdown` beside
  `knitr` in `VignetteBuilder`, which Stage 13's review may take up;
- the same local check has one NOTE, "No news entries found" for `NEWS.md`:
  R finds entries by version number, and "(development version)" has none.
  Stage 7's `# zutsfm 0.1.0` heading clears it. CI does not report it.

### Stage 7 — Release hardening

Turn the working implementation into a supportable release. Depends on
Stages 8 to 11, so that it hardens the zulm runtime, and on Stage 12's full
run. Stage 13's review follows it, and comes before any tag or submission.

Deliverables:

- generate `.Rd` documentation for every exported object and S3 method;
- align `DESCRIPTION`, `NAMESPACE`, `NEWS.md`, README, vignettes, and
  `cran-comments.md` with the implemented surface and the requirements in
  `plan.md`, `roadmap.md`, and `consumer-api.md`;
- validate every relative Markdown link and confirm no maintained document
  describes R1–R5 as deferred, Brulee-backed, or outside `0.1.0`;
- remove unused hard dependencies and verify the Imports/Suggests boundary;
- make all examples and tests network-safe and CRAN-safe;
- run `R CMD check` on a source tarball locally and in GitHub Actions;
- test a clean install followed by the documented TimesFM, Toto, and Chronos-2
  workflows;
- run the complete consumer-contract suite with networking disabled, including
  catalogue filtering, structured errors, cache lifecycle, deterministic
  inference, interrupt cleanup, and the stub-backed `TSFM()` workflow;
- report first-download size and cache behaviour for all three checkpoints;
- record known limitations and supported checkpoint variants;
- keep `Remotes:` for `0.1.0`, which r-universe builds from `main`; it goes
  at CRAN submission, once zulm and zurand are on CRAN (see [Remotes stay for
  `0.1.0`](#remotes-stay-for-010));
- set `Version: 0.1.0` and write the release notes. No stage tags or
  submits: r-actions' `cran-release.yml` caller tags `v0.1.0` at CRAN
  submission, after Stage 13.

Exit gate:

- source-tarball and CI checks have zero errors and zero warnings, all required
  tests pass, the README example works, and no public claim exceeds an
  executable test.

**CI.** `full`: the release stage, which needs a green full run on its merge
commit.

TimesFM-only hardening baseline on 2026-08-14:

- `R CMD check` on the built source tarball reports 0 errors, 0 warnings, 0
  notes, with vignettes enabled; the same commit is green on GitHub Actions
  across macOS, Windows, and Ubuntu devel/release/oldrel-1;
- a second check with `_R_CHECK_DEPENDS_ONLY_=true` is also 0/0/0, proving the
  core installs and its tests run with only the declared Imports;
- the tarball was installed into an empty library and all four documented user
  journeys ran against the real checkpoint from that clean install;
- every relative Markdown link across the seven maintained documents resolves;
- `cran-comments.md` now records the actual check results, the zulm
  runtime, and the opt-in scope of the checkpoint tests;
- known limitations are recorded in the README, including the contract-v1
  boundaries, the CPU-only certification, the per-key `TSFM()` path, the
  route-dependent `.mean`, and the upstream `hilo()` `NA` bound;
- consumer requirements R1–R5 are implemented and tested; R5's constructor
  signature, construction mechanism, return type, optional-dependency handling,
  and per-key handle reuse match `consumer-api.md` exactly;
- the deterministic suite is network-free and covers catalogue filtering,
  structured errors, cache lifecycle, deterministic inference, interrupt
  cleanup, and the stub-backed `TSFM()` workflow.

Current scope decision on 2026-08-23 supersedes the release conclusion in the
dated baseline above. Local full and dependency-only source checks for the
TimesFM implementation report 0 errors, 0 warnings, and two notes (new
submission and local HTML Tidy), and its checkpoint-backed parity job is green.
Those results remain useful regression evidence but do not close Stage 7.

Source-provenance attribution for TimesFM is resolved and the package is
versioned `0.1.0`, but it is no longer a release candidate. Remaining before
the tag: complete and certify Toto and Chronos-2, repeat the full local and
remote validation on all three models, record the green result, and tag.

Remaining on 2026-09-23, after Stages 5 and 6 closed:

- align the README with the catalogue: the introduction names TimesFM as the
  only supported architecture, the model table lists Chronos-2 as
  unregistered, and the paragraph after it still describes Toto and Chronos-2
  as roadmap additions;
- rewrite the `Description` field to name all three supported architectures,
  and add the Toto and Chronos-2 citations beside the TimesFM one;
- extend `inst/COPYRIGHTS` and `Authors@R`, which today name only Google's
  TimesFM derivative, to the Toto and Chronos-2 ports on the same basis: the
  translated files, the pinned upstream revisions, and the Apache-2.0
  derivative-work notice;
- refresh `cran-comments.md` from a full check of the current tree with all
  three checkpoint tiers, and drop the paragraph that says this is not yet the
  release candidate;
- decide the dependabot pull request that bumps the Python reference pin under
  `.agents/`: it fails `R-CMD-check`, so either the pinned generator
  environment stays frozen and the update is declined, or the fixtures are
  regenerated and re-verified under the new pin;
- rerun the full checkpoint tier on `main` and record the green result here.
  No tag and no submission: those belong to CRAN submission, after Stage 13.

The 2026-09-23 list above is closed by the 2026-12-25 close-out below, apart
from the dependabot item, which #40 settled before this stage: each
generator environment is frozen, as its requirements file now says, the
Dependabot alerts on those pins were dismissed by the maintainer, and the
bump (#38) was closed.

Close-out on 2026-12-25, from `main` at `e24f968`, R 4.6.2 on macOS
(Apple M1), zulm 0.1.0 at `19ab59e`:

- `Version: 0.1.0`, a `# zutsfm 0.1.0` NEWS heading (which clears the "No
  news entries found" NOTE), `Language: en-GB` as in zulm and zurand, with
  `inst/WORDLIST`, and `VignetteBuilder: knitr, rmarkdown`;
- the README, the `Description` (all three architectures, each cited),
  `Authors@R` (Datadog, Inc. and Amazon.com, Inc. beside Google LLC) and
  `inst/COPYRIGHTS` name the Toto and Chronos-2 ports' derivative-work basis:
  the translated files, the pinned upstream revisions, Apache-2.0, and the
  two upstream NOTICE files, which `inst/COPYRIGHTS` now reproduces (the
  2026-09 draft said neither upstream had one; both do);
- the README records the known limitations: CPU only, the speed against
  `torch` from Stages 9 and 10, the pinned checkpoint variants, and each
  first-download size; it shows Strom's call (Chronos-2 Small, past-only
  input, quantiles 0.1, 0.5 and 0.9);
- the usage article is a vignette, `vignette("model-usage")`, rerun on zulm,
  with the 2026-09 corrections to its promotion-effect claim and its
  examples;
- carried from the unmerged `review-fixes-and-cran-prep` branch: the
  `inst/COPYRIGHTS`, `Authors@R`, `Description` and README work above, the
  vignette, deleting the unreachable `normalize_architecture()` with a
  catalogue test in its place, one public-loader test per catalogue row (so
  the `toto2` tier reaches `zuk_pretrained()`), the lenient
  `ZUK_RUN_CHECKPOINT_TEST` parser, and no test counts in the fixtures
  README. Dropped as superseded by Stages 8 to 11: the MPS scaler warning
  and its test (no `torch`), `.github/scripts/checkpoint-tier.R` and its
  `R-CMD-check.yaml` changes (the parity jobs moved to `models.yaml`), the
  `cran-comments.md` text (rewritten from the current tree), and
  `.review-fable.md`, a review of the torch ports;
- Imports and Suggests match the code: every Import is called from `R/`,
  every Suggest from a guarded adapter, a test or a vignette, and zurand is
  reached only through zulm;
- `devtools::check()`: 0 errors, 0 warnings, 0 notes.
  `devtools::test(shuffle = TRUE)`: 726 passed, 34 skipped (checkpoint tiers
  and TTM); with `ZUK_RUN_CHECKPOINT_TEST=true`, 1096 passed, 1 skipped
  (TTM). `urlchecker::url_check()`: clean;
- `R CMD check --as-cran` on the built tarball: 1 WARNING, the incoming
  feasibility check's "New submission", `Remotes` and "Strong dependencies
  not in the CRAN or BioC software repositories: zulm", and 1 NOTE, the
  local HTML Tidy being too old. Both are expected until zulm and zurand
  are on CRAN; with `_R_CHECK_DEPENDS_ONLY_=true` and the incoming check
  off, the NOTE alone;
- the tarball installed into an empty library, with zulm and zurand as
  r-universe binaries, and from there the README's quick start, Strom's
  call and journeys 1 to 4 ran for all four checkpoints, plus Chronos-2's
  known-future, past-only and grouped inputs for both sizes. A first
  download of Toto into an empty Hub cache took 4.8 s for 16,583,440 bytes;
- the default suite passed with every proxy and `HF_ENDPOINT` pointed at a
  closed port, an empty `HOME` and an empty Hub cache, and left both empty:
  catalogue filtering, structured errors, cache lifecycle, deterministic
  inference, interrupt cleanup and the stub-backed `TSFM()` workflow
  included.

### Stage 13 — Review

Review the whole package once Stage 7 is merged, before any tag or
submission.

Deliverables:

- run `pkg-critical-review` (`pedrobtz/r-skills`), file its findings and fix
  them;
- then run `pkg-cran-review` and resolve every point.

Exit gate:

- every filed finding is closed, or recorded here as accepted with its
  reason, and the full profile is green on the merge commit.

**CI.** `full`: the last change before submission, which needs a green full
run on its merge commit.

**Tests.** Set by the findings: each fix brings the test that fails without
it.

Close-out on 2026-12-25, reviewing `main` at `8cd8ebf`. `pkg-critical-review`
ran four passes: code (Posit's critical-code-reviewer), behaviour (scripted
counterparts: config.json and safetensors written field by field and byte by
byte, thresholds straddled and equivalent routes compared, against the
cached real checkpoints), tests (review-testing plus the framework audit: 27
hand mutations, 10 killed before the fixes) and style. The review filed
issues #51 to #102, plus #103 split from #32, and it confirmed the earlier
issues #29 to #32, #34, #49 and #50.

Fixed in this stage, each with a test seen failing first:

- blocking: upstream error text was read as a cli template, so a downloaded
  file could run R code (#51); Chronos-2's quantile heads crossed and failed
  the consumer's own call with an internal error (#52); a tsibble with
  several keys was merged into one series (#53); `predict()` ignored the
  index of `new_data` (#54); a trailing `NA` misdated every forecast (#55);
- required, code: Chronos-2 batches depended on neighbours' horizons (#56);
  grouped rows with an interior `NA` were misaligned (#57); future
  covariates were used in row order, and `NA` or factor covariates passed
  (#58); a covariate request to a univariate model was an internal error
  (#59); Toto and Chronos-2 handles kept double-precision weights (#60);
  five unclassed failures (#61); parsnip `context_length` (#62); calendar
  `Date` indices (#64); gappy tsibbles (#65); unpinned arithmetic config
  fields (#67); tensor dtype (#68); Toto contexts shorter than a patch
  (#69); tensor shapes for Toto and Chronos-2 (#50);
- required, tests: #31 (Chronos-2 synthetic weights), #32 (size one byte
  long and on a plain file), #34 (`max_context` straddled), #49 (a failed
  construction leaves the LRU unchanged), and #70 to #80.

Deferred, each with the reason it can wait for `0.2.0` or later:

<!-- markdownlint-disable MD013 -->
| Issue | Finding | Why it can wait |
| --- | --- | --- |
| #29, #30 | fuzzing the checkpoint validators, and its reach | a crash oracle on top of what is now tested by value: every pinned config field one at a time (#71), every tensor's name, shape and dtype (#50, #68), malformed JSON and state dicts (#76); zulm fuzzes the bytes themselves |
| #63 | `...` load options no built-in constructor reads | needs a decision on the consumer surface: a registered constructor may read `config$load_options`, so refusing them means architectures declare what they accept; the cost today is extra resident handles, bounded by the LRU |
| #66 | the class of a size-mismatched download, and its repair | needs a decision between `consumer-api.md` (external) and the current internal class; the file is refused either way, so no wrong result follows |
| #103 | SHA-256 of each pinned file | adds a catalogue column, part of `zuk_models()`'s surface; the size, dtype, shape and config checks refuse every same-size corruption the review produced |
| #84, #86, #87, #88, #97 | questions: a `max_horizon` catalogue column, a horizon guard inside each handle, parsnip quantile predictions, stub ids, `past_xreg()` at fit time | design questions for `0.2.0`; none gives a wrong result on a supported path |
| #81 to #83, #85, #89 | suggestions: a numeric key's type, a memory-bounded LRU, stale handles after re-registering, mixed-horizon conformance probes, named columns from `zuk_run_batches()` | no wrong forecast: types, memory policy and harness strength |
| #90 to #95 | test and CI suggestions: `nosuggests`, a coverage floor, failing parity on skips, a shuffled CI run, the TimesFM constructor, a fork test, withr, oracle-free tests, the generator-pin skip | they strengthen checks that pass today; the suite is green under shuffling |
| #96, #98, #99 | style: `air format`, roxygen that disagrees with behaviour, duplicated helpers | style never blocks a release, and formatting after `0.1.0` keeps this stage's diff readable |
| #100 to #102 | roll-ups of the noted items for code, tests and style | triage after `0.1.0` |
<!-- markdownlint-enable MD013 -->

Two decisions taken while fixing, both forward-compatible:

- a `future` frame without an index column is still read in row order, as
  `?forecast.zuk_model` documents; one with the index is matched on it;
- a past covariate `NA` is refused rather than dropped, because dropping it
  shifts the covariate against its target (`contract-v2.md`).

Chronos-2's crossing repair sorts each step over the trained levels, as the
Toto port does. Upstream `predict_quantiles()` does not sort, and most
Chronos-2 fixtures cross somewhere on the full grid, so parity now compares
with the fixture sorted the same way, and a second test compares the raw
heads with the repair mocked out.

On the branch head, R 4.6.2 on macOS (Apple M1): the default suite under
`devtools::test(shuffle = TRUE)` and every checkpoint tier
(`ZUK_RUN_CHECKPOINT_TEST=true`) are green; the counts, `devtools::check()`
and `--as-cran` are recorded in the pull request.

---

## Engine boundary

The architecture contract is the stable center. Framework integrations are
adapters around it.

```text
optional adapters
  plain R       forecast(), as.data.frame()
  tidyverts     fabletools::as_fable(), TSFM()
  tidymodels    zuk_fit(), zuk_reg()
        |
execution
  validation -> preprocessing -> batching/device -> architecture forward pass
        |
loading
  catalogue -> Hub/cache -> safetensors -> registered architecture -> handle LRU
        |
public contract
  classed errors + capabilities + model handle + quantile forecast + tests
```

Rules:

1. The engine never defines competing ecosystem generics.
2. Optional adapters do not become core runtime dependencies.
3. A model is supported only after conformance and numerical parity both pass.
4. Capability metadata describes executable behaviour, never future intent.
5. Checkpoint revisions used for support claims are immutable commit SHAs.

---

## After `0.1.0`

The next releases first widen the catalogue where the existing ports already
pay for the work, then add the embedding contract that classification models
need, and only then the two remaining forecasting capability representatives.
The order was set by the landscape review of 2026-09-23.

### `0.2.0` candidate — catalogue breadth and the embedding contract

Two cheap forecasting rows that reuse certified code:

- add `Datadog/Toto-2.0-22m` as a second row of the `toto2` architecture with
  its own manifest, configuration validation, and parity fixtures, keeping
  the 4M checkpoint as the CI fixture model;
- port Chronos-Bolt small, reusing the T5 block conventions from the Chronos-2
  port, and certify it under contract v1;
- add a point-only output type so that a checkpoint without native quantiles
  can be honest about it; this unblocks TTM if demand appears.

One new contract, for classification and representation models:

- define an embedding contract beside the forecasting one:
  `embed_fn(context) -> matrix[n, d]`, batched as
  `embed_batch_fn(contexts, device)`, with the same conformance harness
  pattern, capability metadata (`embedding_dim`, required input length,
  channel support), typed errors, and catalogue columns;
- implement Mantis-8M natively and certify it against fixtures generated by
  the pinned `mantis-tsfm` reference, with MantisV2 and Mantis+ as compatible
  checkpoints of the same architecture;
- expose a `zuk_embed()` verb on data frames and panels and a `recipes` step
  in `Suggests`, so any tidymodels classifier consumes the embeddings and
  `zukzeit` ships no classifier of its own;
- keep the forecasting surface unchanged: a model handle advertises the
  contracts it implements, and `forecast()` on an embedding-only model fails
  as a capability error before any tensor work.

Also in `0.2.0`: certify accelerator paths and benchmark batching across the
supported family, and submit to CRAN if `0.1.0` was released only on GitHub.

### `0.3.0` candidate — reconstruction and Granite PatchTST-FM

- extend the output contract for reconstructed historical values and explicit
  missingness masks;
- implement Granite PatchTST-FM R1 and certify its dense quantiles,
  reconstruction semantics, and simultaneous imputation;
- add user-facing retrieval of imputed values without changing ordinary
  forecast output;
- consider MOMENT-1 under the same reconstruction contract, since it also
  serves the embedding contract.

### `0.4.0` candidate — sample paths and Sundial

- add a sample-path output contract with deterministic seed handling and clear
  memory limits;
- implement Sundial's native flow-matching sampler and certify sample-derived
  point, quantile, and interval summaries;
- integrate sample forecasts with plain R and optional adapters without making
  the quantile path depend on sample generation.

### Testing infrastructure — parity without a checkpoint

Not tied to a release, and deliberately not a `0.1.0` blocker: all three models
already pass numerical parity, and the existing gates meet the Stage 7 exit
criteria. This closes a coverage gap rather than a correctness one.

**The gap.** Parity is only exercised where a checkpoint can be downloaded: the
full profile's `parity` job, on macOS, Windows and Linux. Every R CMD check
configuration, and so CRAN and r-universe, runs structural tests only:
batch/loop agreement, determinism, monotone quantiles, masking. Those hold for
any weights, which is what makes them portable and also what limits them. Every arithmetic bug found while porting
Toto and Chronos-2 produced **correct shapes and wrong numbers**, and would have
passed every structural test on every platform:

- unit scaling rewriting the whole forward pass, invisible in the state dict;
- interleaved versus split-half rotary, the two ports needing opposite
  conventions;
- T5's unscaled attention, wrong by a factor of 8 if the conventional
  `1/sqrt(d_kv)` is assumed;
- a per-dimension scale differing from another architecture's by one factor.

**The proposal.** Generate reference outputs from *synthetic* weights rather
than trained ones, and commit both the weights and the expected outputs. The
existing synthetic helpers already build correctly-shaped models with random
weights; this adds the missing half, which is a reference to compare against.

Toto has one such fixture since Stage 11, `toto/synthetic/cross_runtime.json`,
which runs on every R CMD check leg. Its reference is the deleted R `torch`
port's output rather than the official implementation's, so it pins the zulm
graph to a port that passed parity, one step removed from the proposal below.

Sketch:

- extend each `generate-*-reference.py` with a synthetic mode that constructs
  the reduced configuration, writes the weights as a small safetensors file,
  and records the forward-pass outputs;
- commit both under `tests/testthat/fixtures/<arch>/synthetic/`;
- add a parity test that loads the committed weights and asserts agreement,
  gated on zulm alone rather than on `ZUK_RUN_CHECKPOINT_TEST`.

**Cost.** The reduced TimesFM is 41,872 parameters, so about 170 KB committed.
Toto cannot currently be reduced — `toto_constructor()` validates every
dimension against the pinned configuration — so it would either need a
module-level fixture that bypasses the constructor, or a relaxation of that
check for a documented test configuration. That choice is the main design
question and should be settled before any code is written.

**What it buys.** Full-graph numerical parity on every platform in CI, with no
download, catching exactly the class of bug the structural tests cannot see. It
strengthens the first control in the risk table below, which currently depends
entirely on checkpoint-backed fixtures.

### Later releases

- reconsider TTM once the point-only output type from `0.2.0` exists;
- reconsider TiRex-2 only if it offers enough value beyond Chronos-2 to justify
  a second multivariate/covariate architecture;
- conformal and reconciliation examples through existing R packages;
- fine-tuning, LoRA, and mixed precision after inference is mature.

---

## Risks and controls

| Risk | Control |
|---|---|
| Port appears plausible but computes the wrong model | Generate fixtures first; require independent parity and conformance gates. Note this control reaches only the full profile's `parity` job, the configurations that download checkpoints; see *Testing infrastructure* above |
| Checkpoint/config changes upstream | Support immutable SHAs and reject unknown variants explicitly |
| Capability metadata outruns implementation | Test every `TRUE` capability through the public contract |
| zulm operator, memory, or dtype gap | Map each port onto zulm builders before porting it (Stages 8 to 10); a missing operation is an issue in `pedrobtz/zulm` with a minimal repro, not a workaround here |
| Large downloads make tests unreliable | Commit small outputs, mock cache/error paths, keep Hub smoke tests opt-in |
| Repeated adapter fits exhaust process memory | Bound constructed handles with a one-entry default LRU and expose resident status/unload controls |
| Optional frameworks destabilize the core | Keep adapters in `Suggests` and test core installation without them |
| Documentation gets ahead of code | Every supported-model and workflow claim must map to an executable test |
| CI cannot establish release quality | Do not tag `0.1.0` until GitHub Actions runs and is green |
| Maintenance expands faster than correctness coverage | Add one architecture at a time; no model enters the catalogue without parity fixtures |

---

## Definition of done

`0.1.0` is not “the scaffolding is complete.” It is done when a new user can
install the package and obtain reference-matching forecasts from the pinned
TimesFM 2.5, Toto 2.0 4M, and Chronos-2 checkpoints through documented R
workflows, including Chronos-2 multivariate and covariate inputs, with the
results verified continuously by CI. A downstream `tsai` installation can
discover all three checkpoints offline, compare their capabilities and costs,
control download and reuse, handle failures by class, and compose them through
`TSFM()` without private APIs.
