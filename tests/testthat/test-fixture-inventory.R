# The committed Toto and Chronos-2 parity fixtures, checked on every leg.
# The parity tests that replay them need the checkpoints, so without these a
# fixture that went missing or lost its provenance would go unnoticed
# wherever the checkpoint tiers do not run (#78). TimesFM's inventory is in
# test-timesfm-reference.R.

test_that("the Toto fixtures cover every case, pinned to source and checkpoint", {
  dir <- toto_fixture_dir()
  fixtures <- read_fixture_set(dir)
  expect_setequal(names(fixtures), toto_required_fixtures())
  expect_fixture_inventory(
    fixtures, dir,
    source_commit = "46bd92adeeef6b3c2afb21008659f607fa203e38",
    model_id = "Datadog/Toto-2.0-4m",
    revision = "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",
    quantile_levels = zuk_catalogue_get("Datadog/Toto-2.0-4m")$quantile_levels,
    series = function(fixture) length(fixture$context_files)
  )
  for (fixture in fixtures) {
    # The raw forecast() knobs the generator pins (fixtures/README.md).
    expect_identical(fixture$patch_size, 32L)
    expect_identical(fixture$reference$decode_block_size, 0L)
    expect_identical(fixture$reference$scaler_fallback_min_obs, 0L)
    expect_equal(fixture$reference$quantile_real_cap_k, 0)
  }
  # The batch case is two series of different lengths, and the horizon case
  # runs past one patch.
  recorded <- vapply(fixtures$batch_agreement$context_specs, `[[`, integer(1), "length")
  expect_length(unique(recorded), 2L)
  expect_gt(fixtures$long_horizon$horizon, 32L)
})

for (model_id in names(chronos2_checkpoints())) {
  local({
    checkpoint <- chronos2_checkpoints()[[model_id]]
    test_that(paste(model_id, "fixtures cover every mode, pinned to source and checkpoint"), {
      fixtures <- read_fixture_set(checkpoint$dir)
      expect_setequal(names(fixtures), chronos2_required_fixtures())
      expect_fixture_inventory(
        fixtures, checkpoint$dir,
        source_commit = "8589d1988e9676817548e9626738ff06b6ca6370",
        model_id = model_id,
        revision = checkpoint$revision,
        quantile_levels = zuk_catalogue_get(model_id)$quantile_levels,
        # Only the targets are forecast; a covariate has no expected block.
        series = function(fixture) sum(unlist(fixture$targets))
      )
      for (name in names(fixtures)) {
        n <- length(fixtures[[name]]$context_files)
        expect_length(fixtures[[name]]$group_ids, n)
        expect_length(fixtures[[name]]$targets, n)
        expect_length(fixtures[[name]]$future, n)
      }
      # Each covariate mode carries a series that is not a target, and only
      # the future covariate knows values over the horizon.
      for (name in c("future_covariate", "past_covariate")) {
        expect_false(all(unlist(fixtures[[name]]$targets)), info = name)
      }
      future <- fixtures$future_covariate$future
      expect_true(any(lengths(future) == fixtures$future_covariate$horizon))
      expect_true(all(lengths(fixtures$past_covariate$future) == 0L))
      expect_gt(fixtures$context_truncation$context_specs[[1]]$length,
                zuk_catalogue_get(model_id)$max_context)
    })
  })
}
