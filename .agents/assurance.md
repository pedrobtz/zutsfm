# Assurance

How this package meets the shared `assurance.md` rules. CI checks this
file (r-actions `assurance.yml`), so keep the headings and table
columns as they are.

- **Statuses:** a cell is a fact, `gap #<issue>` or `n/a: <reason>`.

## Kinds

`untrusted-input` `spec` `lifecycle`

The evidence, kind by kind (no code spans here: the check reads every one
in this section as a kind):

- untrusted-input: each checkpoint's config.json and model.safetensors come
  from the Hugging Face Hub, at a pinned revision, size-checked but not
  hash-checked (#103).
  jsonlite and zulm's zl_safetensors_read() decode them. zutsfm validates
  what they return, in R/hub.R, R/lifecycle.R, R/arch-*.R and R/*-state.R.
- spec: each native architecture (TimesFM 2.5, Toto 2.0 4M, Chronos-2)
  implements a published model whose reference is its upstream Python
  implementation.
- lifecycle: zuk_pretrained() returns model handles that hold a zulm
  parameter store and graph cache beyond the call, and keeps them in a
  resident LRU (R/lifecycle.R).
- Not compiled, since there is no src/ directory. Not emits: forecasts are R
  objects, and zutsfm writes no bytes that another program reads.

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. Add `(own)` when that workflow is the package's own rather than a
call to r-actions.

| Check      | Status  | Where |
| ---------- | ------- | ----- |
| fuzz       | gap #29 |       |
| fuzz-reach | gap #30 |       |

r-actions `fuzz.yml` fuzzes C with libFuzzer, and zutsfm has no C. An R
harness would come from zufuzz.

## Boundaries

One row per boundary the package crosses. An oracle knows the answer:

- a conformance suite or test vectors;
- a reference implementation;
- a round trip;
- equivalent inputs compared;
- the bytes the other side received.

"No crash" is not an oracle.

The parity fixtures are under `tests/testthat/fixtures/<architecture>/`.
Each records the upstream source commit, checkpoint revision and tolerance
it was generated with (fixtures README). They are replayed under
`ZUK_RUN_CHECKPOINT_TEST`, by `models.yaml`'s `parity-small` (Toto, each
gated pull request) and `parity` (all three, full profile, every OS).

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| TimesFM 2.5 inference on zulm, decode through the key-value cache, every OS | reference implementation: 7 fixtures `timesfm/` from google-research/timesfm `3dae50b2`, checkpoint `1d952420`, the two decode ones in float64 | tests/testthat/test-parity-timesfm.R (models.yaml `parity`) |
| TimesFM cached decode | differential: the uncached re-encode of the grown sequence | tests/testthat/test-timesfm-synthetic.R |
| TimesFM positivity clamp | hand-written value: decodes that go negative come back as `pmax(x, 0)` | tests/testthat/test-timesfm-synthetic.R, "the positivity clamp lifts every negative value to zero" |
| Toto 2.0 4M forward pass on zulm, every OS | reference implementation: fixtures `toto/` from DataDog/toto `46bd92ad`, checkpoint `8306a980` | tests/testthat/test-parity-toto.R (models.yaml `parity`, `parity-small`) |
| Toto zulm graph on synthetic weights, against the deleted torch module | reference implementation, frozen: what the torch Toto module computed on unit-scale synthetic weights after it passed parity, saved in `toto/synthetic/cross_runtime.json` before Stage 11 deleted it; main cannot regenerate it | tests/testthat/test-toto-synthetic.R |
| Chronos-2 forward pass, every input mode, `amazon/chronos-2` | reference implementation: fixtures `chronos2/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `29ec3766`, sorted per step as the port repairs crossings (#52), and the raw heads with the repair mocked out | tests/testthat/test-parity-chronos2.R (models.yaml `parity`) |
| Chronos-2 forward pass, every input mode, `autogluon/chronos-2-small` | reference implementation: fixtures `chronos2/small/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `ddec0131`, sorted and raw as above | tests/testthat/test-parity-chronos2.R (models.yaml `parity`) |
| Chronos-2 crossing repair | hand-written value: a forecast is monotone at every step, and three levels equal those columns of the all-level forecast, on synthetic weights and on the consumer's intermittent series for both checkpoints | tests/testthat/test-chronos2-synthetic.R, tests/testthat/test-parity-chronos2.R |
| Chronos-2 horizon independence | equivalent inputs compared: a series alone equals it beside a longer-horizon neighbour, for series and whole grouped tasks | tests/testthat/test-chronos2-synthetic.R, tests/testthat/test-parity-chronos2.R |
| Chronos-2 group isolation and cross-series information | independent-batch fixture; a second target and a past covariate move the forecast by over 100 times the parity budget; on synthetic weights a grouped batch equals each task alone | tests/testthat/test-parity-chronos2.R, tests/testthat/test-chronos2-synthetic.R |
| batched panel against per-series calls | equivalent inputs compared: batch and loop agree, for synthetic weights and for the real Toto checkpoint | tests/testthat/test-toto-synthetic.R, tests/testthat/test-timesfm-synthetic.R, tests/testthat/test-parity-toto.R |
| architecture output at the engine boundary | hand-written value: an NA, a crossing row and a short result list are each refused with `zuk_error_contract` and its `contract` field | tests/testthat/test-batching.R, "an architecture's output is checked at the engine boundary" |
| contexts at the engine boundary | hand-written value: a recording architecture receives `c(1, 3)` for `c(1, NA, 3)`; a trailing NA, Inf, a value beyond float32, a matrix and a string are refused with `zuk_error_capability` | tests/testthat/test-batching.R |
| grouped tasks with missing values | hand-written value: an NA after a row's first observation in a task of several rows is refused; leading NA and one-row tasks forecast | tests/testthat/test-contract-v2.R |
| panels, indices and covariates from the adapters | hand-written value: several key variables, duplicated (key, index) rows, implicit gaps and a vector `h` refused; a Date index extended by calendar months; `predict()` rows placed at the step their index names; future covariates matched on the index; non-finite and non-numeric covariates refused | tests/testthat/test-forecast-panel.R, tests/testthat/test-forecast-index.R, tests/testthat/test-fit-predict.R, tests/testthat/test-covariates.R, tests/testthat/test-fable-tsfm.R |
| `model.safetensors` tensors, TimesFM | the pinned state layout: every name and shape compared; a transposed, missing, extra or unnamed tensor refused with `zuk_error_checkpoint` | tests/testthat/test-state-dict.R |
| `model.safetensors` state layout, Toto | the pinned state layout: literal shapes from the checkpoint header (48 tensors), and a transposed, short, 1-d or I32 tensor refused with `zuk_error_checkpoint` before the store is built | tests/testthat/test-toto-synthetic.R |
| `model.safetensors` state layout, Chronos-2 | the state layout from the validated config, checked against an independent account; a missing, extra, unnamed, transposed, short, 1-d or non-numeric tensor refused with `zuk_error_checkpoint`, on synthetic weights | tests/testthat/test-chronos2-synthetic.R |
| `model.safetensors`, every model, through zulm's reader | round trip: a store written by `zl_save_safetensors()` read back; a missing or corrupt file refused with `zuk_error_checkpoint`; an empty, unnamed or duplicated state dict, and a tensor not stored as doubles, refused | tests/testthat/test-state-dict.R, tests/testthat/test-lifecycle.R |
| `config.json`, TimesFM | the pinned configuration: each field perturbed alone refused with `zuk_error_checkpoint` (`tensor` is `config.json`); a field left out takes its pinned value | tests/testthat/test-architectures.R |
| `config.json`, Toto | the pinned configuration: each field and flag perturbed alone, `norm_eps` included, refused; a field left out takes its pinned value | tests/testthat/test-toto-synthetic.R |
| `config.json`, Chronos-2 | the two pinned variants accepted; each pinned field and flag of each variant perturbed alone refused, `layer_norm_epsilon`, `rope_theta` and `time_encoding_scale` included; a non-object `chronos_config` refused | tests/testthat/test-architectures.R, tests/testthat/test-chronos2-synthetic.R |
| `config.json` decode | a file that is not JSON refused with `zuk_error_checkpoint`; jsonlite's text carrying `{expr}` or an unbalanced brace is reported as data and never evaluated | tests/testthat/test-lifecycle.R |
| Hub download | an hfhub failure is an external `zuk_error_download` naming the model and file, its text reported as data; a manifest file missing after download is `zuk_error_download` naming it | tests/testthat/test-lifecycle.R |
| downloaded manifest | the catalogue's `size_bytes`: a file one byte short and one byte long refused, through an hfhub blob link and on a plain file; same-size bytes are not compared (#103) | tests/testthat/test-lifecycle.R |
| parity fixture sets | inventory: every case of `toto/`, `chronos2/` and `chronos2/small/` present on every leg, with its provenance, budget and context files | tests/testthat/test-fixture-inventory.R, tests/testthat/test-timesfm-reference.R |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that outlives the call that made it. "Sequences" is
the test of its out-of-order use (abort then read, use after end, use
after free). The guard columns name the test, or say why the guard
cannot apply.

<!-- markdownlint-disable MD013 -->
| Object | Sequences | Fork | Unwind | Owner |
| --- | --- | --- | --- | --- |
| resident model handle (`zuk_model`, LRU) | tests/testthat/test-lifecycle.R: reuse, least-recently-used eviction at a limit of 2, rebuild, `reuse = FALSE`, unload; tests/testthat/test-toto-synthetic.R: a handle restored with `readRDS()` is a recoverable `zuk_error_capability` | n/a: R memory over a zulm store and graph cache, which fork copies and zulm guards (zulm's tests/testthat/test-threads.R, "a graph and a trainer made before a fork run in the child as in the parent"); a forked child's forecasts from the inherited LRU equal the parent's (#33) | tests/testthat/test-batching.R: an interrupt between batches leaves no partial result; tests/testthat/test-lifecycle.R: a failed or interrupted construction leaves the LRU as it was | R's garbage collector: the LRU environment holds the engine's only reference, and `zuk_unload()` drops it (tests/testthat/test-lifecycle.R); the Toto and Chronos-2 handles hold no double-precision weights (test-toto-synthetic.R, test-chronos2-synthetic.R) |
| TimesFM key-value cache (state tensors in the handle's zulm store) | tests/testthat/test-timesfm-synthetic.R: a single-block call holds no cache, a decode call declares it, and a decode after every row is poisoned with NaN matches the first | n/a: held in the handle's zulm store buffer, which fork copies with the rest of the handle (the row above); a child's decode writes its own copy and leaves the parent's forecasts unchanged (#33) | tests/testthat/test-timesfm-synthetic.R, the NaN test: a call writes every row before it reads it, so a decode an interrupt stopped leaves nothing the next call reads | the handle's runtime environment: released with the handle |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit the package enforces. "Straddled by" is the test of
`limit - 1`, `limit` and `limit + 1` on every path that reaches it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| `max_horizon` | forecast steps | tests/testthat/test-capabilities.R: 1024 accepted, 1025 and 0 refused |
| `max_horizon`, Toto (768) | forecast steps | tests/testthat/test-toto-synthetic.R: 767 and 768 run, 769 refused with `zuk_error_capability` |
| TimesFM position budget (16384, shared by context and output blocks) | patch positions | tests/testthat/test-architectures.R: the usable context shrinks as the horizon claims output blocks; a horizon leaving no room is refused |
| `max_context` | time points per series | tests/testthat/test-batching.R (recording architecture), tests/testthat/test-timesfm-synthetic.R (also at a horizon that crosses an output block) and tests/testthat/test-toto-synthetic.R: limit - 1, limit and limit + 1 equal the forecast of the pre-truncated series; Chronos-2 by the checkpoint tier (8192) |
| minimum context, Toto (one 32-point patch) | time points per series | tests/testthat/test-toto-synthetic.R: 1, 16 and 31 refused with `zuk_error_context_length`, 32 forecasts a constant exactly |
| `zuk.max_loaded_models` | resident handles | tests/testthat/test-lifecycle.R: at 2, one, two and three loads; at 1 a second load evicts; 0 stores none; -1, 1.5, NA and 2^31 refused |
| `batch_size` | series per forward pass | tests/testthat/test-batching.R: five series in batches of two; tests/testthat/test-contract-v2.R: two 3-row tasks at 5, 6 and 7 |
| `quantile_horizon_length`, TimesFM handle (1024 for the checkpoint) | forecast steps | tests/testthat/test-timesfm-synthetic.R: 32 accepted and 33 refused (synthetic head of 32) |
| TimesFM cache rows per call, at most 512 | patches | n/a: a group needs at most 508 rows by construction, so 512 ± 1 cannot be reached; tests/testthat/test-timesfm-synthetic.R covers the mixed-horizon batch that exceeded it before grouping |
<!-- markdownlint-enable MD013 -->
