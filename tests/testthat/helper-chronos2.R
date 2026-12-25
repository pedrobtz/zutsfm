# Helpers for the Chronos-2 parity tests (test-parity-chronos2.R). They live
# here rather than in the test file because `devtools::test(shuffle = TRUE)`
# reorders a file's top-level expressions, so a test could run before the
# function it calls had been defined.

# Every pinned checkpoint, its revision, and where its fixtures live.
chronos2_checkpoints <- function() {
  list(
    "amazon/chronos-2" = list(
      revision = "29ec3766d36d6f73f0696f85560a422f50e8498c",
      dir = test_path("fixtures", "chronos2")
    ),
    "autogluon/chronos-2-small" = list(
      revision = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
      dir = test_path("fixtures", "chronos2", "small")
    )
  )
}

# Each checkpoint must carry a fixture for every required input mode: the
# exit gate is "every mode", so a missing file is a failure, not a skip.
chronos2_required_fixtures <- function() {
  c("typical", "short_context", "long_horizon", "mixed_sign", "flat_context",
    "independent_batch", "future_covariate", "multivariate", "past_covariate",
    "long_context", "context_truncation")
}

# Chronos-2 runs on zulm, so its checkpoint tests need no LibTorch.
skip_unless_chronos2_checkpoint <- function() {
  skip_unless_checkpoint("chronos2")
  skip_if_not_installed("jsonlite")
}

read_chronos2_fixture <- function(path) {
  fixture <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  fixture$contexts <- lapply(fixture$context_files, function(file) {
    full <- file.path(dirname(path), file)
    readBin(full, "numeric", n = file.size(full) %/% 4L, size = 4L, endian = "little")
  })
  fixture
}

chronos2_fixture <- function(model_id, name) {
  read_chronos2_fixture(
    file.path(chronos2_checkpoints()[[model_id]]$dir, paste0(name, ".json"))
  )
}

# One constructed module per checkpoint for the whole file: the base model
# takes seconds to build, and every test here only reads from it.
chronos2_models <- new.env(parent = emptyenv())

chronos2_checkpoint_model <- function(model_id) {
  if (!is.null(chronos2_models[[model_id]])) return(chronos2_models[[model_id]])
  revision <- chronos2_checkpoints()[[model_id]]$revision
  paths <- vapply(
    c("config.json", "model.safetensors"),
    function(file) hfhub::hub_download(model_id, file, revision = revision),
    character(1)
  )
  config <- jsonlite::fromJSON(paths[["config.json"]])
  config$model_id <- model_id
  config$revision <- revision
  config$device <- "cpu"
  model <- chronos2_constructor(
    config, zulm::zl_safetensors_read(paths[["model.safetensors"]])
  )
  assign(model_id, model, envir = chronos2_models)
  model
}

fixture_groups <- function(fixture) {
  list(
    id = unlist(fixture$group_ids),
    target = unlist(fixture$targets),
    future = lapply(fixture$future, function(values) {
      if (!length(values)) NULL else unlist(values)
    })
  )
}

expected_matrix <- function(fixture, series) {
  matrix(unlist(fixture$expected_quantiles[[series]]),
         nrow = as.integer(fixture$horizon), byrow = TRUE)
}

predict_fixture <- function(model, fixture, groups = fixture_groups(fixture),
                            contexts = fixture$contexts,
                            levels = unlist(fixture$quantile_levels)) {
  model$predict_batch_fn(
    contexts, rep(as.integer(fixture$horizon), length(contexts)), levels,
    device = "cpu", groups = groups
  )
}
