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
  jsonlite and the safetensors package decode them (zulm's
  `zl_safetensors_read()` for Toto, since Stage 8). zutsfm validates what
  they return, in R/hub.R, R/lifecycle.R, R/arch-*.R and R/*-state.R.
- spec: each native architecture (TimesFM 2.5, Toto 2.0 4M, Chronos-2)
  implements a published model whose reference is its upstream Python
  implementation.
- lifecycle: zuk_pretrained() returns model handles that hold torch modules
  (a zulm parameter store and graph cache for Toto, since Stage 8) beyond
  the call, and keeps them in a resident LRU (R/lifecycle.R).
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
gated pull request) and `parity` (all three, full profile).

<!-- markdownlint-disable MD013 -->
| Boundary                                                              | Oracle                                                                                                                          | Carried by                                                                                                       |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| TimesFM 2.5 forward pass                                              | reference implementation: fixtures `timesfm/` from google-research/timesfm `3dae50b2`, checkpoint `1d952420`                    | tests/testthat/test-parity-timesfm.R                                                                             |
| Toto 2.0 4M forward pass on zulm, without LibTorch, every OS          | reference implementation: fixtures `toto/` from DataDog/toto `46bd92ad`, checkpoint `8306a980`                                  | tests/testthat/test-parity-toto.R (models.yaml `parity-zulm`, `parity-small`)                                    |
| zulm graph against the torch Toto module                              | reference implementation: the torch port, on unit-scale synthetic weights                                                       | tests/testthat/test-toto-synthetic.R                                                                             |
| Chronos-2 forward pass, every input mode, `amazon/chronos-2`          | reference implementation: fixtures `chronos2/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `29ec3766`        | tests/testthat/test-parity-chronos2.R                                                                            |
| Chronos-2 forward pass, every input mode, `autogluon/chronos-2-small` | reference implementation: fixtures `chronos2/small/` from amazon-science/chronos-forecasting `8589d198`, checkpoint `ddec0131`  | tests/testthat/test-parity-chronos2.R                                                                            |
| batched panel against per-series calls                                | equivalent inputs compared: batch and loop agree, for synthetic weights and for the real Toto checkpoint                        | tests/testthat/test-toto-synthetic.R, tests/testthat/test-timesfm-synthetic.R, tests/testthat/test-parity-toto.R |
| `model.safetensors` header and tensors, TimesFM                       | the pinned state layout: every name and shape compared, and a corrupt header refused with `zuk_error_checkpoint`                | tests/testthat/test-state-dict.R                                                                                 |
| `model.safetensors` and `config.json`, Toto                           | the pinned configuration: an incompatible variant refused                                                                       | tests/testthat/test-toto-synthetic.R                                                                             |
| `model.safetensors`, Toto, through zulm's reader                      | round trip: a store written by `zl_save_safetensors()` read back; a missing or corrupt file refused with `zuk_error_checkpoint` | tests/testthat/test-runtime.R                                                                                    |
| `model.safetensors` and `config.json`, Chronos-2                      | the pinned configuration and weight map: no test without the 478 MB checkpoint                                                  | gap #31                                                                                                          |
| downloaded manifest                                                   | the catalogue's `size_bytes`: a file of the wrong size is never tested                                                          | gap #32                                                                                                          |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that outlives the call that made it. "Sequences" is
the test of its out-of-order use (abort then read, use after end, use
after free). The guard columns name the test, or say why the guard
cannot apply.

<!-- markdownlint-disable MD013 -->
| Object                                   | Sequences                                                                          | Fork    | Unwind                                                                                                                                         | Owner                                                                                                                                       |
| ---------------------------------------- | ---------------------------------------------------------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| resident model handle (`zuk_model`, LRU) | tests/testthat/test-lifecycle.R: reuse, eviction, rebuild, `reuse = FALSE`, unload | gap #33 | tests/testthat/test-batching.R: an interrupt between batches leaves no partial result; a handle enters the LRU only after construction returns | R's garbage collector: the LRU environment holds the engine's only reference, and `zuk_unload()` drops it (tests/testthat/test-lifecycle.R) |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit the package enforces. "Straddled by" is the test of
`limit - 1`, `limit` and `limit + 1` on every path that reaches it.

<!-- markdownlint-disable MD013 -->
| Limit                   | Unit                    | Straddled by                                                              |
| ----------------------- | ----------------------- | ------------------------------------------------------------------------- |
| `max_horizon`           | forecast steps          | tests/testthat/test-capabilities.R: 1024 accepted, 1025 and 0 refused     |
| `max_context`           | time points per series  | gap #34                                                                   |
| `zuk.max_loaded_models` | resident handles        | tests/testthat/test-lifecycle.R: at 1 a second load evicts, 0 stores none |
| `batch_size`            | series per forward pass | tests/testthat/test-batching.R: five series in batches of two             |
<!-- markdownlint-enable MD013 -->
