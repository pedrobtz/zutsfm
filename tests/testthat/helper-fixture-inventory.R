# Helpers for test-fixture-inventory.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

# Every committed case in `dir`, read without simplification, named by file.
read_fixture_set <- function(dir) {
  files <- list.files(dir, pattern = "\\.json$", full.names = TRUE)
  fixtures <- lapply(files, jsonlite::fromJSON, simplifyVector = FALSE)
  names(fixtures) <- tools::file_path_sans_ext(basename(files))
  fixtures
}

# What every fixture of a set shares: its schema, provenance and budget, a
# context file of the recorded length for each context, and one horizon by
# levels block of expected quantiles for each forecast series.
expect_fixture_inventory <- function(fixtures, dir, source_commit, model_id,
                                     revision, quantile_levels, series) {
  for (name in names(fixtures)) {
    fixture <- fixtures[[name]]
    expect_identical(fixture$schema_version, 1L, info = name)
    expect_identical(fixture$name, name, info = name)
    expect_identical(fixture$source_commit, source_commit, info = name)
    expect_identical(fixture$model_id, model_id, info = name)
    expect_identical(fixture$revision, revision, info = name)
    expect_equal(unlist(fixture$quantile_levels), quantile_levels, info = name)
    expect_equal(fixture$atol, 1e-4, info = name)
    expect_equal(fixture$rtol, 1e-5, info = name)

    files <- file.path(dir, unlist(fixture$context_files))
    expect_length(files, length(fixture$context_specs))
    expect_true(all(file.exists(files)), info = name)
    recorded <- vapply(fixture$context_specs, function(spec) as.numeric(spec$length), numeric(1))
    expect_identical(file.size(files) / 4, recorded, info = name)

    expected <- fixture$expected_quantiles
    expect_length(expected, series(fixture))
    for (block in expected) {
      expect_length(block, fixture$horizon)
      expect_true(all(lengths(block) == length(quantile_levels)), info = name)
    }
  }
}
