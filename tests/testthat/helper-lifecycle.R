# Helpers for test-lifecycle.R. They live here rather than in the
# test file because `devtools::test(shuffle = TRUE)` reorders a file's
# top-level expressions, so a test could otherwise run before the helper
# it calls was defined.

cache_test_record <- function(model_id) {
  list(
    model_id = model_id,
    architecture = "cache-test",
    revision = paste0(strrep(substr(model_id, nchar(model_id), nchar(model_id)), 40)),
    state = "supported",
    max_context = 32L,
    quantile_levels = NULL,
    multivariate = FALSE,
    past_covariates = FALSE,
    future_covariates = FALSE,
    n_params = 0,
    size_bytes = 0,
    license = "MIT",
    manifest = c("config.json", "model.safetensors")
  )
}

with_cache_test_loader <- function(code) {
  records <- lapply(c("fixture/a", "fixture/b", "fixture/c"), cache_test_record)
  builds <- 0L
  constructor <- function(config, weights) {
    builds <<- builds + 1L
    new_zuk_model(
      architecture = "cache-test",
      config = config,
      capabilities = new_zuk_capabilities("cache-test", 32L),
      predict_fn = function(context, h, quantile_levels) {
        matrix(0, nrow = h, ncol = length(quantile_levels))
      },
      model_id = config$model_id,
      revision = config$revision,
      device = config$device,
      params = list(build = builds, identity = new.env(parent = emptyenv()))
    )
  }
  zuk_register_arch("cache-test", constructor, overwrite = TRUE)
  on.exit(rm("cache-test", envir = zutsfm:::.zuk_registry), add = TRUE)
  on.exit(zuk_unload(), add = TRUE)
  zuk_unload()

  local_mocked_bindings(
    zuk_catalogue_records = function() records,
    zuk_download = function(model_id, revision, progress) {
      c("config.json" = "config.json", "model.safetensors" = "model.safetensors")
    },
    zuk_resolve_config = function(model_id, revision, paths, record, device,
                                   load_options) {
      list(
        config = list(
          architecture = "cache-test",
          model_id = model_id,
          revision = revision,
          device = device,
          load_options = load_options
        ),
        weights = NULL,
        paths = paths
      )
    },
    # Lets a test key a handle on a device other than the CPU.
    zuk_resolve_device = function(device = NULL) device %||% "cpu",
    zuk_manifest_cached = function(...) FALSE
  )
  force(code)
}

# A one-tensor safetensors file, written by zulm.
zuk_test_safetensors <- function(path) {
  p <- zulm::zl_params()
  zulm::zl_param(p, "weight", 1L, init = zulm::zl_init_ones())
  zulm::zl_save_safetensors(p, path)
  invisible(path)
}

# Upstream error text that cli would read as a glue template if it were
# passed as a message bullet (#51): one expression that would run, and one
# brace that would not parse. The expression sets ZUK_TEST_EVAL, so a test
# can tell whether it ran.
hostile_upstream_text <- function() {
  c(eval = "bad {Sys.setenv(ZUK_TEST_EVAL = 'ran')} text", unbalanced = "bad { text")
}

expect_not_evaluated <- function() {
  expect_identical(Sys.getenv("ZUK_TEST_EVAL", "unset"), "unset")
}

# The model ids that hold a resident handle, in order.
resident_ids <- function() {
  status <- zuk_cache_status()
  sort(status$model_id[status$resident])
}
