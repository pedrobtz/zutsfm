# zutsfm

**An inference engine for time-series foundation models, natively in
R.**

The target is simple: given a supported pretrained checkpoint and a
numeric context, `zutsfm` produces predictive quantiles.

R already has every layer a foundation-model forecasting stack needs —
Hub access (`hfhub`), checkpoint format (`safetensors`), a native tensor
runtime ([`zulm`](https://github.com/pedrobtz/zulm)), temporal
structures (`tsibble`), forecast distributions (`distributional`),
backtesting (`rsample`), reconciliation and metrics (`fabletools`), and
conformal calibration (`conformalForecast`). What it lacks is the
**model layer**: a catalogue of natively implemented time-series
foundation models (TSFMs) behind one capability-aware interface.
`zutsfm` provides that layer:

- **One loader.** `zuk_pretrained("...")` resolves a supported model
  into a uniform handle. TimesFM 2.5, Toto 2.0 4M and Chronos-2 are the
  supported native architectures; the weight-free `stub` remains the
  fast engine test fixture.
- **One contract.** Every architecture implements
  `predict_fn(context, h, quantile_levels)`, and an architecture that
  takes grouped targets and covariates (contract 1.1, Chronos-2) also
  takes a structured input. See
  [`` ?`zuk-architecture-contract` ``](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md)
  and verify yours with
  [`zuk_check_architecture()`](https://pedrobtz.github.io/zutsfm/reference/zuk_check_architecture.md).
- **Capability metadata, checked first.**
  [`zuk_capabilities()`](https://pedrobtz.github.io/zutsfm/reference/zuk_capabilities.md)
  reports context and horizon limits, trained quantile levels, the
  multivariate and covariate flags, and the weight licence. A flag is
  `TRUE` only where an executable, parity-tested path exists; sample
  paths and fine-tuning are `FALSE` for every model.
- **An offline checkpoint catalogue.**
  [`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
  lists only checkpoints that passed the support gates;
  `zuk_models(state = NULL)` also exposes experimental and scaffold
  records. Listing only probes the local Hub cache and never downloads
  anything.
- **One forecast object** backed by `distributional`.

### Framework-neutral by design

The engine has no opinion about where your context came from or where
the quantiles go. Interfaces to the surrounding ecosystem are **optional
adapters of equal standing**, all in `Suggests`:

| Adapter | Surface | Needs |
|----|----|----|
| plain R | [`forecast()`](https://generics.r-lib.org/reference/forecast.html) on a `data.frame`, [`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) | — |
| tidyverts | [`fabletools::as_fable()`](https://fabletools.tidyverts.org/reference/as-fable.html) → `fable`; [`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) inside [`fabletools::model()`](https://fabletools.tidyverts.org/reference/model.html) | `fabletools`, `tsibble` |
| tidymodels | [`zuk_fit()`](https://pedrobtz.github.io/zutsfm/reference/zuk_fit.md) / [`predict()`](https://rdrr.io/r/stats/predict.html) | — |
| tidymodels | [`zuk_reg()`](https://pedrobtz.github.io/zutsfm/reference/zuk_reg.md) parsnip spec, tunable `context_length` | `parsnip`, `dials` |

There are two routes into the tidyverts, and they trade convenience for
throughput. `forecast(model, panel, h) |> fabletools::as_fable()` runs
**one batched call** across every series.
[`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) composes
inside
[`fabletools::model()`](https://fabletools.tidyverts.org/reference/model.html)
next to ARIMA or ETS, but fabletools evaluates one key at a time, so the
engine sees a batch of one per series; the checkpoint is loaded once and
reused from the resident cache. Note that fabletools derives `.mean`
from the distribution, so a
[`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) fable
reports the distribution’s mean while the other routes report the
engine’s exact median —
[`median()`](https://rdrr.io/r/stats/median.html) recovers the point
forecast on any route. See
[`vignette("timesfm-zero-shot")`](https://pedrobtz.github.io/zutsfm/articles/timesfm-zero-shot.md).

`zutsfm` deliberately does **not** define competing
[`forecast()`](https://generics.r-lib.org/reference/forecast.html) or
`as_fable()` generics: it re-exports
[`generics::forecast`](https://generics.r-lib.org/reference/forecast.html)
and registers its `as_fable` method onto `fabletools`, so attaching
`zutsfm` alongside them never masks the verbs.

## Installation

``` r

# install.packages("pak")
pak::pak("pedrobtz/zutsfm")
```

zutsfm is not on CRAN yet. It needs
[zulm](https://github.com/pedrobtz/zulm) and
[zurand](https://github.com/pedrobtz/zurand), which are not on CRAN
either, so `pak` takes both from GitHub through the `Remotes` field.
zulm vendors its tensor library and compiles it, so nothing else is
needed: no Python, no LibTorch.

Weights are downloaded on first use through `hfhub`, once, and reused
from its cache. Use
[`zuk_download()`](https://pedrobtz.github.io/zutsfm/reference/zuk_download.md)
to prefetch them explicitly. The first download of each supported
checkpoint is:

| Checkpoint                        | Parameters | First download |
|-----------------------------------|------------|----------------|
| `Datadog/Toto-2.0-4m`             | 4.1M       | 17 MB          |
| `autogluon/chronos-2-small`       | 28M        | 112 MB         |
| `amazon/chronos-2`                | 119M       | 478 MB         |
| `google/timesfm-2.5-200m-pytorch` | 231M       | 925 MB         |

Each is one `model.safetensors` file plus a small `config.json`.

## Quick start

``` r

library(zutsfm)

history <- data.frame(
  time = 1:24,
  value = 100 + cumsum(sin((1:24) * pi / 6))
)

# Weight-free random-walk fixture for exercising the engine shell.
model <- zuk_pretrained("stub")
zuk_capabilities(model)

# Plain-R engine path.
fc <- forecast(model, history, h = 6, index = "time", target = "value")
as.data.frame(fc)

# Optional tidyverts adapter.
fc |> fabletools::as_fable()

# Or compose the model inside a mable, next to any other tidyverts model.
history_ts <- tsibble::as_tsibble(history, index = time)
fits <- fabletools::model(history_ts, zutsfm = TSFM(value, model_id = "stub"))
fabletools::forecast(fits, h = 6)
```

Swap `"stub"` for any supported model id and the same code runs the real
checkpoint.

### A real checkpoint: Chronos-2 Small on past values only

The smallest Chronos-2, from the history of one series alone, with three
quantiles. This is the call [Strom](https://github.com/pedrobtz/Strom)
makes, and a committed test replays it against the pinned reference
(`test-parity-chronos2.R`):

``` r

model <- zuk_pretrained("autogluon/chronos-2-small") # 112 MB, once

hourly <- data.frame(
  time = seq(as.POSIXct("2026-01-01", tz = "UTC"), by = "hour",
             length.out = 24 * 28),
  load = 50 + 10 * sin(2 * pi * (1:(24 * 28)) / 24) + rnorm(24 * 28)
)

fc <- forecast(model, hourly, h = 72, index = "time", target = "load",
               quantile_levels = c(0.1, 0.5, 0.9))
head(as.data.frame(fc))
```

Every level asked for must be one the checkpoint was trained on: 0.1,
0.5 and 0.9 are among the small model’s 13. Covariates and grouped
targets are optional, and leaving them out, as here, forecasts from past
values only.

Vignettes:
[`vignette("timesfm-zero-shot")`](https://pedrobtz.github.io/zutsfm/articles/timesfm-zero-shot.md)
walks the whole public surface on a real checkpoint;
[`vignette("model-usage")`](https://pedrobtz.github.io/zutsfm/articles/model-usage.md)
compares the three models and shows Chronos-2’s covariates and groups;
[`vignette("electricity-demand")`](https://pedrobtz.github.io/zutsfm/articles/electricity-demand.md)
scores it against seasonal naive, ETS, and ARIMA on held-out data;
[`vignette("zero-shot-workflow")`](https://pedrobtz.github.io/zutsfm/articles/zero-shot-workflow.md)
and
[`vignette("rolling-origin-tuning")`](https://pedrobtz.github.io/zutsfm/articles/rolling-origin-tuning.md)
cover the engine and tuning with the stub.

## Developing an architecture

Architecture authors can implement and verify the public execution
contract:

``` r

my_arch <- function(config, weights) {
  new_zuk_model(
    architecture = "my-arch",
    config       = config,
    capabilities = new_zuk_capabilities("my-arch", max_context = 512L),
    predict_fn   = function(context, h, quantile_levels) {
      # ... -> matrix[h, length(quantile_levels)]
    }
  )
}

zuk_check_architecture(my_arch)          # contract conformance gate
```

The checkpoint catalogue is owned and curated by `zutsfm`. Registering a
constructor with
[`zuk_register_arch()`](https://pedrobtz.github.io/zutsfm/reference/zuk_register_arch.md)
changes only the current session’s architecture mapping; it does not add
a row to
[`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
or make an arbitrary model ID loadable through
[`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md),
[`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md), or
parsnip. Catalogue inclusion requires an immutable checkpoint revision,
manifest, licence metadata, contract conformance, and committed
numerical-parity evidence to be reviewed in this repository.
Independently constructed `zuk_model` handles can use the plain
[`forecast()`](https://generics.r-lib.org/reference/forecast.html) path
without catalogue registration.

## Model catalogue

The programmatic catalogue is the source of truth:

``` r

zuk_models() # safe default: supported checkpoints only
```

| Model | id | Runtime | Status |
|----|----|----|----|
| Stub | `stub` | plain R | executable random-walk test fixture; not a foundation model |
| TimesFM 2.5 | `google/timesfm-2.5-200m-pytorch` | zulm, CPU | supported native point and 0.1–0.9 quantile inference |
| Toto 2.0 4M | `Datadog/Toto-2.0-4m` | zulm, CPU | supported native 0.1–0.9 quantile inference |
| Chronos-2 | `amazon/chronos-2` | zulm, CPU | supported native inference, 21 quantile levels; multivariate targets, past-only and known-future covariates |
| Chronos-2 Small | `autogluon/chronos-2-small` | zulm, CPU | supported, the same architecture at 28M parameters (112 MB), 13 quantile levels; the same input modes |
| TTM (TinyTimeMixer) | `ibm-granite/granite-timeseries-ttm-r2` | none | registered scaffold; deferred until point-only output is supported |

A row is supported only after it passes both the architecture
conformance gate and every committed numerical-parity fixture against
the pinned official implementation, at its pinned checkpoint revision.
The two Chronos-2 rows share one port and each has its own fixtures, one
per input mode: univariate, multivariate, past-only covariate,
known-future covariate, independent batch, and the full 8192-point
context.

Granite PatchTST-FM and Sundial are the selected later capability
representatives. Planned models do not appear in
[`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
until their metadata and executable support gates are complete.

[`zuk_models()`](https://pedrobtz.github.io/zutsfm/reference/zuk_models.md)
is package-owned: `supported` means the checkpoint has passed `zutsfm`’s
release gates, not that another package registered a constructor in the
current session.

#### Horizon and effective context

TimesFM’s 16,384 positions cover the context **and** the forecast, and a
request consumes whole 128-value output blocks, so the history actually
used is `16384 - ceiling(h / 128) * 128`:

| Horizon            | Observations used                   |
|--------------------|-------------------------------------|
| 1–128              | 16,256 (the reported `max_context`) |
| 129–256            | 16,128                              |
| 1024 (the maximum) | 15,360                              |

`max_context` reports the best case. Longer histories are truncated to
the most recent values, per series — a forecast never depends on which
other series share its batch.

### Checkpoint provenance, cache, size, and licence

Every supported row is pinned to one checkpoint revision, and its parity
fixtures to one commit of the official implementation:

| Model | Official source, pinned commit | Checkpoint revision |
|----|----|----|
| TimesFM 2.5 | [google-research/timesfm](https://github.com/google-research/timesfm) `3dae50b2` | `1d952420` |
| Toto 2.0 4M | [DataDog/toto](https://github.com/DataDog/toto) `46bd92ad` | `8306a980` |
| Chronos-2 | [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) `8589d198` | `29ec3766` |
| Chronos-2 Small | the same | `ddec0131` |

`zuk_models()$revision` gives the full SHAs. The catalogue never
resolves a moving `main` branch for curated support metadata.

`cached` means every file in the checkpoint’s static manifest is already
in the cache managed by `hfhub`. Probes always set
`local_files_only = TRUE`. `hfhub` uses `HUGGINGFACE_HUB_CACHE` when set
and otherwise defaults to `~/.cache/huggingface/hub`; `zutsfm` does not
create a second disk cache. A known incomplete manifest is `FALSE`,
while `NA` means the catalogue entry has no manifest definition yet.

`size_bytes` is a static first-download estimate exposed before loading:
the size of the checkpoint’s `model.safetensors`, for example
925,181,104 bytes (about 925 MB, or 882 MiB) for TimesFM, excluding the
small `config.json` and live tensor/runtime overhead. The catalogue’s
`license` column is the upstream **weight** licence: Apache-2.0 for
every curated record.

The original `zutsfm` code is MIT licensed. The native TimesFM, Toto 2.0
and Chronos-2 ports are translations of the official Python
implementations above, so they are modified derivative works under
Apache-2.0. Each port’s files carry a modification notice and retain the
upstream copyright: Google LLC for TimesFM, Datadog, Inc. for Toto and
Amazon.com, Inc. or its affiliates for Chronos-2. `inst/COPYRIGHTS`
lists the translated files and the pinned revisions, and reproduces the
upstream NOTICE files, and the complete Apache licence is installed with
the package. `zutsfm` reports upstream weight terms and never accepts
gated-repository terms on a user’s behalf.

### Download and constructed-handle lifecycle

Disk files and live R objects are deliberately separate:

``` r

zuk_cache_status()
zuk_unload() # releases resident handles; does not delete Hub files
```

`zuk_download(model_id, revision = NULL)` explicitly fetches a curated
checkpoint manifest and returns its local paths invisibly without
constructing a module.
[`zuk_pretrained()`](https://pedrobtz.github.io/zutsfm/reference/zuk_pretrained.md)
rejects non-supported catalogue states before any download or tensor
work.

Constructed handles use an R-session least-recently-used cache keyed by
model ID, immutable revision, resolved device, and every load-affecting
option. `options(zuk.max_loaded_models = 1L)` is the default; `0L`
disables resident reuse. `reuse = FALSE` constructs a fresh handle
without changing the existing cached handle or deleting downloaded
files.

## Known limitations

- **Quantiles only.** Every model returns trained quantile levels, and a
  level a checkpoint was not trained on is refused. There are no sample
  paths and no fine-tuning. Only Chronos-2 takes multivariate targets
  and covariates; TimesFM and Toto are univariate (contract 1.0).
  Unsupported requests are declared `FALSE` and rejected before
  inference rather than silently ignored.
- **Only the pinned checkpoints.** Each supported row is one checkpoint
  at one revision. Another revision, a fine-tuned copy, or another size
  of the same family is refused before download, and each port checks
  the configuration and every tensor’s name and shape against its pinned
  checkpoint. The Chronos-2 port accepts exactly the two pinned
  configurations, `amazon/chronos-2` and `autogluon/chronos-2-small`.
- **CPU only.** TimesFM, Toto and Chronos-2 run on zulm, which computes
  on the CPU, so `device` is `NULL`, `"auto"` or `"cpu"`, and every
  handle is on the CPU. Any other `device` fails with a classed
  `zuk_error_device` before a checkpoint is loaded. zulm computes on one
  thread unless
  [`zulm::zl_threads()`](https://pedrobtz.github.io/zulm/reference/zl_threads.html)
  sets more.
- **Slower than LibTorch for most calls.** zulm’s f32 matrix product is
  about ten times slower than LibTorch’s through Accelerate on the
  machine measured, an Apple M1. There, against the R `torch` ports that
  zulm replaced, both on one thread: Strom’s call (Chronos-2 Small, 8192
  values, `h = 72`) takes 0.82 s against 0.19 s, or 0.46 s elapsed on
  four threads; TimesFM takes 1.1 times as long on 1024 values with
  `h = 24` and 2 times on 16,256 values with `h = 128`, while a
  1024-step decode from 2048 values takes half as long, because zulm
  keeps the key-value cache in place. Loading a checkpoint takes 2.6 to
  2.8 times as long. The gap is likely smaller on x86, where it was not
  measured.
- **The first download is large.** See the table under
  [Installation](#installation): 17 MB for Toto up to 925 MB for
  TimesFM, once per checkpoint.
- **[`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) is
  not batched.** fabletools evaluates one key at a time. Use
  `forecast(model, panel, h) |> fabletools::as_fable()` for throughput.
- **`.mean` differs by route.** fabletools derives it from the
  distribution, so a
  [`TSFM()`](https://pedrobtz.github.io/zutsfm/reference/TSFM.md) fable
  reports the distribution’s mean where the other routes report the
  engine’s exact median.
  [`median()`](https://rdrr.io/r/stats/median.html) recovers the point
  forecast anywhere.
- **`hilo()` can return an `NA` bound.** `fabletools::hilo(fc, 80)`
  computes `(1 - 80/100)/2`, which lands two ulps below `0.1`;
  `distributional`’s percentile distribution does not extrapolate past
  its outermost stored percentile and returns `NA`. This is upstream
  behaviour. Request levels that bracket the interval you need, or read
  quantiles from the forecast directly.
- **Effective context shrinks with the horizon** — see the table above.
- **Missing values are dropped, not modelled.** A series’ `NA` values
  are removed before the forward pass. A series whose last value is `NA`
  is refused, because the forecast would be dated from the wrong row. So
  is a `tsibble` with implicit gaps, and, in a grouped Chronos-2 task,
  an `NA` after a row’s first observation. Toto needs at least one
  32-point patch of context.
- **Chronos-2 quantiles are sorted.** Its quantile heads can cross, most
  often on intermittent series, so each step is sorted over the trained
  levels before the requested ones are taken. Where upstream’s heads
  cross, these values differ from upstream `predict_quantiles()`.
- **Reference fixtures are not bit-reproducible across machines.**
  Regenerating under the same pinned environment on different hardware
  moves expected outputs by a couple of float32 ulps, which is why
  parity uses an `atol`/`rtol` budget.

## Scope

`zutsfm` owns the model layer and thin adapters only. Backtesting,
metrics, reconciliation, conformal calibration, tuning, and feature
engineering are delegated to the existing R stack.

Explicitly **out of scope**: hosted-API models (`nixtlar` covers
TimeGPT), training from scratch, and distributed execution. `zutsfm`
runs open weights locally; anything served over a network belongs to its
own client.

See the [release
roadmap](https://github.com/pedrobtz/zutsfm/blob/main/.agents/roadmap.md)
and [implementation
plan](https://github.com/pedrobtz/zutsfm/blob/main/.agents/plan.md) for
the staged plan and full gap analysis.
