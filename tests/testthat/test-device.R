# Every model runs on zulm, which is CPU-only until it has a GPU backend
# (roadmap, Stage 11): every valid request resolves to the CPU, and a GPU
# request is a recoverable, classed error before anything is loaded.

test_that("device strings are validated", {
  expect_true(is_valid_device("auto"))
  expect_true(is_valid_device("cpu"))
  expect_false(is_valid_device("mps"))
  expect_false(is_valid_device("cuda"))
  expect_false(is_valid_device("cuda:1"))
  expect_false(is_valid_device("gpu"))
  expect_false(is_valid_device(NA_character_))
  expect_false(is_valid_device(c("cpu", "cpu")))
  expect_false(is_valid_device(1))
})

test_that("every valid request resolves to the CPU", {
  withr::local_options(zuk.device = NULL)
  expect_identical(zuk_resolve_device(), "cpu")
  expect_identical(zuk_resolve_device(NULL), "cpu")
  expect_identical(zuk_resolve_device("auto"), "cpu")
  expect_silent(expect_identical(zuk_resolve_device("cpu"), "cpu"))
  withr::local_options(zuk.device = "cpu")
  expect_identical(zuk_resolve_device(), "cpu")
})

test_that("a GPU request is a recoverable device error", {
  for (device in c("cuda", "cuda:1", "mps")) {
    error <- capture_zuk_error(zuk_resolve_device(device))
    expect_s3_class(error, "zuk_error_device")
    expect_s3_class(error, "zuk_error_recoverable")
    expect_identical(error$requested_device, device)
    expect_match(conditionMessage(error), "no GPU backend")
  }
  # The option is read the same way as the argument.
  withr::local_options(zuk.device = "cuda")
  expect_error(zuk_resolve_device(), class = "zuk_error_device")
})

test_that("an invalid device string is a device error", {
  for (device in list("gpu", "cuda:x", NA_character_, c("cpu", "cpu"), 1)) {
    error <- capture_zuk_error(zuk_resolve_device(device))
    expect_s3_class(error, "zuk_error_device")
    expect_match(conditionMessage(error), "Invalid")
  }
})

test_that("a GPU request fails before a checkpoint is downloaded", {
  reached <- FALSE
  local_mocked_bindings(zuk_download = function(...) {
    reached <<- TRUE
    stop("download reached")
  })
  expect_error(
    zuk_pretrained("autogluon/chronos-2-small", device = "cuda"),
    class = "zuk_error_device"
  )
  expect_false(reached)
  expect_error(zuk_pretrained("stub", device = "mps"), class = "zuk_error_device")
  expect_error(
    zuk_run_batches(zuk_pretrained("stub"), list(cumsum(rep(1, 40))), 3L,
                    c(0.1, 0.5, 0.9), device = "cuda"),
    class = "zuk_error_device"
  )
  zuk_unload()
})

test_that("zuk_set_device() is gone", {
  expect_false(exists("zuk_set_device", envir = asNamespace("zutsfm"), inherits = FALSE))
  expect_false("zuk_set_device" %in% getNamespaceExports("zutsfm"))
})
