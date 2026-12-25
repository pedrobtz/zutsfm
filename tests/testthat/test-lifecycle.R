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
  # Every model runs on the CPU today, so the device here is one a future
  # backend could resolve; the resolver is mocked (helper-lifecycle.R).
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
  config_path <- withr::local_tempfile(fileext = ".json")
  writeLines('{"model_type":"fixture"}', config_path)
  weight_path <- withr::local_tempfile(fileext = ".safetensors")
  zuk_test_safetensors(weight_path)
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

test_that("the safetensors reader leaves no file connection open", {
  path <- withr::local_tempfile(fileext = ".safetensors")
  zuk_test_safetensors(path)
  gc()
  before <- rownames(showConnections())
  record <- cache_test_record("fixture/a")
  record$size_bytes <- unname(file.info(path)$size)

  state <- zutsfm:::zuk_load_state_dict(path, record, config = list())

  expect_named(state, "weight")
  expect_equal(as.numeric(state$weight), 1)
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

# Regression: the port tests construct handles by calling each architecture's
# constructor directly, which bypasses zuk_pretrained() entirely. Deriving the
# architecture from config.json rather than from the curated record left two of
# three supported checkpoints unloadable through the documented path -- Toto's
# config names no architecture, and Chronos-2's names `t5` -- and nothing
# caught it.
#
# One test per catalogue row rather than one loop over all of them: a single
# test would skip unless every checkpoint is enabled, so the `toto2` tier that
# models.yaml runs on every gated pull request would never reach the loader.
for (row_index in seq_len(nrow(zuk_models()))) {
  local({
    row <- zuk_models()[row_index, ]
    test_that(sprintf("%s loads through the public loader", row$model_id), {
      skip_unless_checkpoint(row$architecture)
      withr::defer(zuk_unload())

      model <- zuk_pretrained(row$model_id)
      expect_s3_class(model, "zuk_model")
      expect_identical(model$architecture, row$architecture)
      expect_identical(model$model_id, row$model_id)
      expect_identical(model$revision, row$revision)
      expect_identical(model$capabilities$max_context, row$max_context)
    })
  })
}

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
  for (size in c(65, 63)) {
    record$size_bytes <- size
    error <- capture_zuk_error(validate_downloaded_manifest(record, paths))
    expect_s3_class(error, "zuk_error_checkpoint")
    expect_identical(error$tensor, "model.safetensors")
    expect_identical(as.numeric(error$actual), 64)
  }
})

test_that("a plain manifest file one byte short or one byte long is refused", {
  # The symlinked case above skips where links cannot be made, so the size
  # check is held on a regular file too, on every leg (#32).
  dir <- withr::local_tempdir()
  weight <- file.path(dir, "model.safetensors")
  writeBin(as.raw(seq_len(64) %% 256), weight)
  paths <- c(config.json = weight, model.safetensors = weight)
  record <- list(model_id = "fixture/model", revision = "abc", size_bytes = 64)

  expect_identical(validate_downloaded_manifest(record, paths), paths)
  for (size in c(65, 63)) {
    record$size_bytes <- size
    error <- expect_error(validate_downloaded_manifest(record, paths),
                          class = "zuk_error_checkpoint")
    expect_identical(error$tensor, "model.safetensors")
    expect_identical(error$expected, size)
    expect_identical(as.numeric(error$actual), 64)
  }
})

test_that("a config.json parse error is reported as data, never evaluated", {
  # jsonlite quotes the offending text in its message, and cli would read
  # that message as a glue template (#51).
  withr::local_envvar(ZUK_TEST_EVAL = NA)
  record <- cache_test_record("fixture/a")
  config <- withr::local_tempfile(fileext = ".json")
  texts <- c(
    eval = paste0('{"', strrep("a", 60), '": 1, x{Sys.setenv(ZUK_TEST_EVAL=1)}}'),
    unbalanced = '{"a": }'
  )
  for (text in texts) {
    writeLines(text, config)
    error <- expect_error(
      zuk_resolve_config("fixture/a", record$revision,
                         paths = c(config.json = config), record = record),
      class = "zuk_error_checkpoint"
    )
    expect_identical(error$tensor, "config.json")
    expect_not_evaluated()
  }
})

test_that("a safetensors read error is reported as data, never evaluated", {
  withr::local_envvar(ZUK_TEST_EVAL = NA)
  path <- withr::local_tempfile(fileext = ".safetensors")
  zuk_test_safetensors(path)
  record <- cache_test_record("fixture/a")
  for (text in hostile_upstream_text()) {
    local_mocked_bindings(
      zl_safetensors_read = function(path) stop(text),
      .package = "zulm"
    )
    error <- expect_error(zuk_load_state_dict(path, record, list()),
                          class = "zuk_error_checkpoint")
    expect_identical(error$tensor, "model.safetensors")
    expect_identical(error$actual, text)
    expect_not_evaluated()
  }
})

test_that("a Hub download error is reported as data, never evaluated", {
  withr::local_envvar(ZUK_TEST_EVAL = NA)
  record <- cache_test_record("fixture/a")
  local_mocked_bindings(zuk_catalogue_records = function() list(record))
  for (text in hostile_upstream_text()) {
    local_mocked_bindings(hub_download = function(...) stop(text), .package = "hfhub")
    error <- expect_error(zuk_download("fixture/a", progress = FALSE),
                          class = "zuk_error_download")
    expect_identical(conditionMessage(error$parent), text)
    expect_not_evaluated()
  }
})

test_that("a failed parsnip registration warns with its error as data", {
  skip_if_not_installed("parsnip")
  withr::local_envvar(ZUK_TEST_EVAL = NA)
  for (text in hostile_upstream_text()) {
    local_mocked_bindings(make_zuk_reg = function() stop(text))
    expect_warning(
      zutsfm:::.onLoad(NULL, "zutsfm"),
      class = "rlang_warning"
    )
    expect_not_evaluated()
  }
})

test_that("a manifest file missing after download is a download error naming it", {
  dir <- withr::local_tempdir()
  weight <- file.path(dir, "model.safetensors")
  writeBin(as.raw(seq_len(64) %% 256), weight)
  paths <- c(config.json = file.path(dir, "config.json"), model.safetensors = weight)
  record <- list(model_id = "fixture/model", revision = "abc", size_bytes = 64)

  error <- expect_error(validate_downloaded_manifest(record, paths),
                        class = "zuk_error_download")
  expect_identical(error$file, "config.json")
  expect_identical(error$model_id, "fixture/model")
})

test_that("a config.json that is not JSON is a checkpoint error", {
  record <- cache_test_record("fixture/a")
  config <- withr::local_tempfile(fileext = ".json")
  writeLines("{not json", config)
  error <- expect_error(
    zuk_resolve_config("fixture/a", record$revision,
                       paths = c(config.json = config), record = record),
    class = "zuk_error_checkpoint"
  )
  expect_identical(error$tensor, "config.json")
  expect_identical(error$model_id, "fixture/a")
})

test_that("a state dict that is empty or unnamed is a checkpoint error", {
  path <- withr::local_tempfile(fileext = ".safetensors")
  zuk_test_safetensors(path)
  record <- cache_test_record("fixture/a")
  for (state in list(list(), list(1, 2), stats::setNames(list(1, 2), c("w", "w")))) {
    local_mocked_bindings(zl_safetensors_read = function(path) state, .package = "zulm")
    error <- expect_error(zuk_load_state_dict(path, record, list()),
                          class = "zuk_error_checkpoint")
    expect_identical(error$tensor, "model.safetensors")
  }
})

test_that("a tensor not stored as doubles is refused by name", {
  # zulm returns integer storage for an I32 tensor; a header flipped from F32
  # keeps the file size, so only its storage type gives it away (#68).
  path <- withr::local_tempfile(fileext = ".safetensors")
  zuk_test_safetensors(path)
  record <- cache_test_record("fixture/a")
  for (bad in list(1:3, c(TRUE, FALSE), array(1:4, c(2L, 2L)))) {
    local_mocked_bindings(
      zl_safetensors_read = function(path) list(weight = c(0.5, 1), bias = bad),
      .package = "zulm"
    )
    error <- expect_error(zuk_load_state_dict(path, record, list()),
                          class = "zuk_error_checkpoint")
    expect_identical(error$tensor, "bias")
    expect_s3_class(error, "zuk_error_internal")
  }
})

test_that("the handle cache evicts the least recently used handle", {
  # At a limit of 1, evicting the least recently used handle and evicting
  # the oldest are the same; at 2 they are not (#72).
  withr::local_options(zuk.max_loaded_models = 2L)
  with_cache_test_loader({
    a <- zuk_pretrained("fixture/a")
    expect_identical(resident_ids(), "fixture/a")
    zuk_pretrained("fixture/b")
    expect_identical(resident_ids(), c("fixture/a", "fixture/b"))
    # A hit makes `a` the most recently used, so `b` is the one evicted.
    expect_identical(zuk_pretrained("fixture/a")$params$identity, a$params$identity)
    zuk_pretrained("fixture/c")
    expect_identical(resident_ids(), c("fixture/a", "fixture/c"))
    expect_identical(zuk_pretrained("fixture/a")$params$identity, a$params$identity)

    # Three loads with no hit between them evict the first.
    zuk_unload()
    for (id in c("fixture/a", "fixture/b", "fixture/c")) zuk_pretrained(id)
    expect_identical(resident_ids(), c("fixture/b", "fixture/c"))
  })
})

test_that("a resident cache limit that is not a count is refused without a warning", {
  with_cache_test_loader({
    # 3e9 and 2^31 are whole numbers past the integer range (#61).
    for (value in list(-1, 1.5, NA, NA_real_, NaN, Inf, 3e9, 2^31, "2", c(1, 2), TRUE)) {
      withr::local_options(zuk.max_loaded_models = value)
      expect_no_warning(
        error <- expect_error(zuk_pretrained("fixture/a"), class = "zuk_error_capability")
      )
      expect_identical(error$capability, "resident_cache_size")
      expect_identical(resident_ids(), character())
    }
    withr::local_options(zuk.max_loaded_models = .Machine$integer.max)
    expect_identical(zuk_max_loaded_models(), .Machine$integer.max)
    withr::local_options(zuk.max_loaded_models = 2)
    expect_identical(zuk_max_loaded_models(), 2L)
  })
})

test_that("a failed or interrupted construction leaves the handle cache as it was", {
  # zuk_pretrained() caches a handle only once its constructor has returned
  # it, so a construction that fails part-way leaves nothing to serve (#49).
  withr::local_options(zuk.max_loaded_models = 2L)
  with_cache_test_loader({
    first <- zuk_pretrained("fixture/a")
    working <- zuk_registry_get("cache-test")
    expect_unchanged <- function() {
      entries <- zuk_resident_entries()
      expect_identical(vapply(entries, `[[`, character(1), "model_id"), "fixture/a")
      expect_identical(entries[[1]]$handle$params$identity, first$params$identity)
    }

    zuk_register_arch("cache-test", function(config, weights) {
      rlang::abort("Construction failed.", class = "test_construction_failure")
    }, overwrite = TRUE)
    expect_error(zuk_pretrained("fixture/b"), class = "test_construction_failure")
    expect_unchanged()

    zuk_register_arch("cache-test", function(config, weights) {
      stop(structure(list(message = "", call = NULL), class = c("interrupt", "condition")))
    }, overwrite = TRUE)
    interrupted <- tryCatch(zuk_pretrained("fixture/b"), interrupt = function(e) "interrupted")
    expect_identical(interrupted, "interrupted")
    expect_unchanged()

    # The next load builds afresh rather than serving anything left over.
    zuk_register_arch("cache-test", working, overwrite = TRUE)
    second <- zuk_pretrained("fixture/b")
    expect_identical(second$params$build, first$params$build + 1L)
    expect_identical(resident_ids(), c("fixture/a", "fixture/b"))
  })
})
