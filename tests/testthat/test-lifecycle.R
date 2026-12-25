test_that("identical loads reuse a handle and the default LRU evicts", {
  old <- getOption("zuk.max_loaded_models")
  on.exit(options(zuk.max_loaded_models = old), add = TRUE)
  options(zuk.max_loaded_models = 1L)

  with_cache_test_loader({
    first <- zuk_pretrained("fixture/a", device = "cpu")
    again <- zuk_pretrained("fixture/a", device = "cpu")
    expect_identical(first$params$identity, again$params$identity)
    expect_identical(first$params$build, 1L)

    second <- zuk_pretrained("fixture/b", device = "cpu")
    expect_identical(second$params$build, 2L)
    status <- zuk_cache_status()
    expect_identical(status$model_id[status$resident], "fixture/b")

    rebuilt <- zuk_pretrained("fixture/a", device = "cpu")
    expect_identical(rebuilt$params$build, 3L)
    expect_false(identical(first$params$identity, rebuilt$params$identity))
  })
})

test_that("device and load-affecting options form distinct resident keys", {
  old <- getOption("zuk.max_loaded_models")
  on.exit(options(zuk.max_loaded_models = old), add = TRUE)
  options(zuk.max_loaded_models = 4L)

  with_cache_test_loader({
    cpu <- zuk_pretrained("fixture/a", device = "cpu", precision = "float32")
    mps <- zuk_pretrained("fixture/a", device = "mps", precision = "float32")
    alternate <- zuk_pretrained("fixture/a", device = "cpu", precision = "float64")
    reordered <- zuk_pretrained(
      "fixture/a", device = "cpu", second = 2, first = 1
    )
    reordered_again <- zuk_pretrained(
      "fixture/a", device = "cpu", first = 1, second = 2
    )

    expect_false(identical(cpu$params$identity, mps$params$identity))
    expect_false(identical(cpu$params$identity, alternate$params$identity))
    expect_identical(reordered$params$identity, reordered_again$params$identity)
    status <- zuk_cache_status()
    expect_setequal(status$device[status$resident], c("cpu", "mps"))
    expect_identical(sum(status$resident), 4L)
  })
})

test_that("reuse FALSE bypasses construction reuse and zero disables storage", {
  old <- getOption("zuk.max_loaded_models")
  on.exit(options(zuk.max_loaded_models = old), add = TRUE)
  options(zuk.max_loaded_models = 1L)

  with_cache_test_loader({
    cached <- zuk_pretrained("fixture/a")
    fresh <- zuk_pretrained("fixture/a", reuse = FALSE)
    expect_false(identical(cached$params$identity, fresh$params$identity))
    expect_identical(zuk_pretrained("fixture/a")$params$identity, cached$params$identity)

    zuk_unload()
    options(zuk.max_loaded_models = 0L)
    one <- zuk_pretrained("fixture/a")
    two <- zuk_pretrained("fixture/a")
    expect_false(identical(one$params$identity, two$params$identity))
    expect_false(any(zuk_cache_status()$resident))
  })
})

test_that("unload filters resident handles and never changes disk state", {
  old <- getOption("zuk.max_loaded_models")
  on.exit(options(zuk.max_loaded_models = old), add = TRUE)
  options(zuk.max_loaded_models = 3L)

  with_cache_test_loader({
    zuk_pretrained("fixture/a", device = "cpu")
    zuk_pretrained("fixture/a", device = "mps")
    zuk_pretrained("fixture/b", device = "cpu")
    expect_identical(zuk_unload("fixture/a", device = "cpu"), 1L)
    status <- zuk_cache_status()
    expect_false(any(status$resident & status$model_id == "fixture/a" & status$device == "cpu"))
    expect_true(any(status$resident & status$model_id == "fixture/a" & status$device == "mps"))
    expect_false(any(status$disk_cached, na.rm = TRUE))
  })
})

test_that("explicit prefetch downloads the manifest without construction", {
  skip_if_no_torch()
  config_path <- tempfile(fileext = ".json")
  writeLines('{"model_type":"fixture"}', config_path)
  weight_path <- tempfile(fileext = ".safetensors")
  safetensors::safe_save_file(list(weight = torch::torch_ones(1)), weight_path)
  calls <- character()
  record <- cache_test_record("fixture/a")
  record$state <- "scaffold"
  record$size_bytes <- unname(file.info(weight_path)$size)

  local_mocked_bindings(zuk_catalogue_records = function() list(record))
  local_mocked_bindings(
    hub_download = function(repo_id, filename, revision, ...) {
      calls <<- c(calls, filename)
      if (identical(filename, "config.json")) config_path else weight_path
    },
    .package = "hfhub"
  )
  paths <- zuk_download("fixture/a", progress = FALSE)
  expect_setequal(names(paths), record$manifest)
  expect_setequal(calls, record$manifest)
  expect_identical(ls(envir = zutsfm:::.zuk_handle_cache), character())
})

test_that("safetensors readers close their file connections deterministically", {
  skip_if_no_torch()
  path <- tempfile(fileext = ".safetensors")
  safetensors::safe_save_file(list(weight = torch::torch_ones(1)), path)
  gc()
  before <- rownames(showConnections())
  record <- cache_test_record("fixture/a")
  record$architecture <- "cache-test"
  record$size_bytes <- unname(file.info(path)$size)

  metadata <- zutsfm:::zuk_read_safetensors_metadata(path, record)
  state <- zutsfm:::zuk_load_state_dict(path, record, config = list())

  expect_named(metadata, "weight")
  expect_s3_class(state$weight, "torch_tensor")
  expect_setequal(rownames(showConnections()), before)
})

test_that("download failures retain external policy and checkpoint identity", {
  record <- cache_test_record("fixture/a")
  local_mocked_bindings(zuk_catalogue_records = function() list(record))
  local_mocked_bindings(
    hub_download = function(...) stop("offline"),
    .package = "hfhub"
  )
  error <- expect_error(
    zuk_download("fixture/a", progress = FALSE),
    class = "zuk_error_download"
  )
  expect_s3_class(error, "zuk_error_external")
  expect_identical(error$model_id, "fixture/a")
  expect_identical(error$file, "config.json")
})

test_that("unknown revisions and unregistered architectures fail before download", {
  record <- cache_test_record("fixture/a")
  reached_download <- FALSE
  local_mocked_bindings(
    zuk_catalogue_records = function() list(record),
    zuk_download = function(...) {
      reached_download <<- TRUE
      stop("download reached")
    }
  )
  revision_error <- expect_error(
    zuk_pretrained("fixture/a", revision = strrep("f", 40)),
    class = "zuk_error_capability"
  )
  expect_identical(revision_error$capability, "revision")
  expect_false(reached_download)

  record$architecture <- "not-registered"
  architecture_error <- expect_error(
    zuk_pretrained("fixture/a"),
    class = "zuk_error_capability"
  )
  expect_identical(architecture_error$capability, "architecture")
  expect_false(reached_download)
})

test_that("every supported checkpoint loads through the public loader", {
  # Regression: the port tests construct handles by calling each architecture's
  # constructor directly, which bypasses zuk_pretrained() entirely. Deriving the
  # architecture from config.json rather than from the curated record left two
  # of three supported checkpoints unloadable through the documented path --
  # Toto's config names no architecture, and Chronos-2 names a class no alias
  # covers -- and nothing caught it.
  # This one walks every supported row, so it needs all of them.
  for (architecture in zuk_models()$architecture) skip_unless_checkpoint(architecture)
  skip_if_no_torch()

  supported <- zuk_models()
  for (index in seq_len(nrow(supported))) {
    model <- zuk_pretrained(supported$model_id[[index]])
    expect_s3_class(model, "zuk_model")
    expect_identical(model$architecture, supported$architecture[[index]])
    expect_identical(model$model_id, supported$model_id[[index]])
    expect_identical(model$capabilities$max_context, supported$max_context[[index]])
    zuk_unload()
  }
})

test_that("a manifest file that hfhub linked into its blobs is sized at the blob", {
  # hfhub's snapshot files are symlinks wherever the cache supports them,
  # and on Windows file.info() sizes the link, 0, not its target (#41).
  dir <- withr::local_tempdir()
  blob <- file.path(dir, "blob")
  writeBin(as.raw(seq_len(64) %% 256), blob)
  link <- file.path(dir, "model.safetensors")
  skip_if_not(isTRUE(suppressWarnings(file.symlink(blob, link))),
              "This file system cannot make symlinks.")
  paths <- c(config.json = blob, model.safetensors = link)
  record <- list(model_id = "fixture/model", revision = "abc", size_bytes = 64)

  expect_identical(validate_downloaded_manifest(record, paths), paths)
  record$size_bytes <- 65
  error <- capture_zuk_error(validate_downloaded_manifest(record, paths))
  expect_s3_class(error, "zuk_error_checkpoint")
  expect_identical(as.numeric(error$actual), 64)
})
