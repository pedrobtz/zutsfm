# Helpers for test-parity-toto.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

toto_fixture_dir <- function() test_path("fixtures", "toto")

# Every committed case, so a fixture that goes missing fails the gate rather
# than shrinking it. Each reaches a branch the others do not (roadmap,
# Stage 5).
toto_required_fixtures <- function() {
  c("batch_agreement", "flat_context", "long_horizon", "mixed_sign",
    "short_context", "typical")
}

skip_unless_toto_checkpoint <- function() {
  skip_unless_checkpoint("toto2")
  skip_if_not_installed("zulm")
  skip_if_not_installed("jsonlite")
  skip_if_not(
    dir.exists(toto_fixture_dir()) &&
      length(list.files(toto_fixture_dir(), pattern = "\\.json$")) > 0,
    "No Toto golden fixtures; generate them per fixtures/README.md."
  )
}

read_toto_fixture <- function(path) {
  fixture <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  fixture$contexts <- lapply(fixture$context_files, function(file) {
    connection <- file(file.path(dirname(path), file), open = "rb")
    on.exit(close(connection), add = TRUE)
    readBin(connection, "numeric", n = file.size(file.path(dirname(path), file)) %/% 4L,
            size = 4L, endian = "little")
  })
  fixture
}

toto_checkpoint_model <- function(revision) {
  paths <- vapply(
    c("config.json", "model.safetensors"),
    function(file) hfhub::hub_download("Datadog/Toto-2.0-4m", file, revision = revision),
    character(1)
  )
  config <- jsonlite::fromJSON(paths[["config.json"]])
  config$model_id <- "Datadog/Toto-2.0-4m"
  config$revision <- revision
  config$device <- "cpu"
  toto_constructor(config, zulm::zl_safetensors_read(paths[["model.safetensors"]]))
}
