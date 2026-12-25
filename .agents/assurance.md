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
  from the Hugging Face Hub, at a pinned revision but not hash-checked.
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
| Boundary                                                                    | Oracle                                                                                                                                                                                                                           | Carried by                                                                                                       |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| TimesFM 2.5 inference on zulm, decode through the key-value cache, every OS | reference implementation: 7 fixtures `timesfm/` from google-research/timesfm `3dae50b2`, checkpoint `1d952420`, the two decode ones in float64                                                                                   | tests/testthat/test-parity-timesfm.R (models.yaml `parity`)                                                      |
| TimesFM cached decode                                                       | differential: the uncached re-encode of the grown sequence                                                                                                                                                                       | tests/testthat/test-timesfm-synthetic.R                                                                          |
| Toto 2.0 4M forward pass on zulm, every OS                                  | reference implementation: fixtures `toto/` from DataDog/toto `46bd92ad`, checkpoint `8306a980`                                                                                                                                   | tests/testthat/test-parity-toto.R (models.yaml `parity`, `parity-small`)                                         |
| Toto zulm graph on synthetic weights, against the deleted torch module      | reference implementation, frozen: what the torch Toto module computed on unit-scale synthetic weights after it passed parity, saved in `toto/synthetic/cross_runtime.json` before Stage 11 deleted it; main cannot regenerate it | tests/testthat/test-toto-synthetic.R                                                                             |
| Chronos-2 forward pass, every input mode, `amazon/chronos-2`                | reference implementation: fixtures `chronos2/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `29ec3766`                                                                                                         | tests/testthat/test-parity-chronos2.R (models.yaml `parity`)                                                     |
| Chronos-2 forward pass, every input mode, `autogluon/chronos-2-small`       | reference implementation: fixtures `chronos2/small/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `ddec0131`                                                                                                   | tests/testthat/test-parity-chronos2.R (models.yaml `parity`)                                                     |
| Chronos-2 group isolation and cross-series information                      | independent-batch fixture; a second target and a past covariate move the forecast by over 100 times the parity budget                                                                                                            | tests/testthat/test-parity-chronos2.R                                                                            |
| batched panel against per-series calls                                      | equivalent inputs compared: batch and loop agree, for synthetic weights and for the real Toto checkpoint                                                                                                                         | tests/testthat/test-toto-synthetic.R, tests/testthat/test-timesfm-synthetic.R, tests/testthat/test-parity-toto.R |
| `model.safetensors` tensors, TimesFM                                        | the pinned state layout: every name and shape compared; a transposed, missing, extra or unnamed tensor refused with `zuk_error_checkpoint`                                                                                       | tests/testthat/test-state-dict.R                                                                                 |
| `config.json`, Toto                                                         | the pinned configuration: an incompatible variant refused with `zuk_error_checkpoint`                                                                                                                                            | tests/testthat/test-toto-synthetic.R                                                                             |
| `model.safetensors` state layout, Toto                                      | the weight map's names only: a tensor of the wrong shape loads and fails at forecast time with a zulm error                                                                                                                      | gap #50                                                                                                          |
| `model.safetensors`, every model, through zulm's reader                     | round trip: a store written by `zl_save_safetensors()` read back; a missing or corrupt file refused with `zuk_error_checkpoint`                                                                                                  | tests/testthat/test-state-dict.R                                                                                 |
| `config.json`, Chronos-2                                                    | the two pinned variants accepted, every hybrid of them refused with `zuk_error_checkpoint`                                                                                                                                       | tests/testthat/test-architectures.R                                                                              |
| `model.safetensors` state layout, Chronos-2                                 | the weight map's names only, as for Toto (#50), and no test of a refusal without the 478 MB checkpoint                                                                                                                           | gap #31                                                                                                          |
| downloaded manifest                                                         | the catalogue's `size_bytes`: a file one byte short is refused (tests/testthat/test-lifecycle.R); one byte long is untested                                                                                                      | gap #32                                                                                                          |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that outlives the call that made it. "Sequences" is
the test of its out-of-order use (abort then read, use after end, use
after free). The guard columns name the test, or say why the guard
cannot apply.

<!-- markdownlint-disable MD013 -->
| Object                                                             | Sequences                                                                                                                                                                   | Fork                                                                                                                                                                                                                                                                                | Unwind                                                                                                                                                                 | Owner                                                                                                                                       |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| resident model handle (`zuk_model`, LRU)                           | tests/testthat/test-lifecycle.R: reuse, eviction, rebuild, `reuse = FALSE`, unload                                                                                          | n/a: R memory over a zulm store and graph cache, which fork copies and zulm guards (zulm's tests/testthat/test-threads.R, "a graph and a trainer made before a fork run in the child as in the parent"); a forked child's forecasts from the inherited LRU equal the parent's (#33) | tests/testthat/test-batching.R: an interrupt between batches leaves no partial result; a failed construction leaving the LRU unchanged is gap #49                      | R's garbage collector: the LRU environment holds the engine's only reference, and `zuk_unload()` drops it (tests/testthat/test-lifecycle.R) |
| TimesFM key-value cache (state tensors in the handle's zulm store) | tests/testthat/test-timesfm-synthetic.R: a single-block call holds no cache, a decode call declares it, and a decode after every row is poisoned with NaN matches the first | n/a: held in the handle's zulm store buffer, which fork copies with the rest of the handle (the row above); a child's decode writes its own copy and leaves the parent's forecasts unchanged (#33)                                                                                  | tests/testthat/test-timesfm-synthetic.R, the NaN test: a call writes every row before it reads it, so a decode an interrupt stopped leaves nothing the next call reads | the handle's runtime environment: released with the handle                                                                                  |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit the package enforces. "Straddled by" is the test of
`limit - 1`, `limit` and `limit + 1` on every path that reaches it.

<!-- markdownlint-disable MD013 -->
| Limit                                                               | Unit                    | Straddled by                                                                                                                                                                               |
| ------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `max_horizon`                                                       | forecast steps          | tests/testthat/test-capabilities.R: 1024 accepted, 1025 and 0 refused                                                                                                                      |
| `max_context`                                                       | time points per series  | gap #34                                                                                                                                                                                    |
| `zuk.max_loaded_models`                                             | resident handles        | tests/testthat/test-lifecycle.R: at 1 a second load evicts, 0 stores none                                                                                                                  |
| `batch_size`                                                        | series per forward pass | tests/testthat/test-batching.R: five series in batches of two                                                                                                                              |
| `quantile_horizon_length`, TimesFM handle (1024 for the checkpoint) | forecast steps          | tests/testthat/test-timesfm-synthetic.R: 32 accepted and 33 refused (synthetic head of 32)                                                                                                 |
| TimesFM cache rows per call, at most 512                            | patches                 | n/a: a group needs at most 508 rows by construction, so 512 ± 1 cannot be reached; tests/testthat/test-timesfm-synthetic.R covers the mixed-horizon batch that exceeded it before grouping |
<!-- markdownlint-enable MD013 -->
