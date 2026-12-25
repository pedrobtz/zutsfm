# The per-architecture runtime switch (R/runtime.R): which ports run on
# zulm (every native one, since Stage 10), the device a zulm port resolves
# to, and the loader that reads a zulm port's weights without torch. None
# of it needs a checkpoint.

test_that("every native port runs on zulm", {
  expect_identical(zuk_arch_runtime("toto2"), "zulm")
  expect_identical(zuk_arch_runtime("chronos2"), "zulm")
  expect_identical(zuk_arch_runtime("timesfm"), "zulm")
  expect_identical(zuk_arch_runtime(NULL), "torch")
  # Every zulm architecture is a registered one, so the switch cannot name
  # a port that does not exist.
  expect_true(all(zuk_zulm_architectures() %in% zuk_registry_archs()))
})

test_that("a zulm port resolves every device request to the CPU", {
  withr::local_options(zuk.device = NULL)
  expect_identical(zuk_resolve_runtime_device(NULL, "zulm"), "cpu")
  expect_identical(zuk_resolve_runtime_device("auto", "zulm"), "cpu")
  expect_identical(zuk_resolve_runtime_device("cpu", "zulm"), "cpu")
  expect_warning(
    expect_identical(zuk_resolve_runtime_device("cuda", "zulm"), "cpu"),
    "falling back"
  )
  expect_warning(
    expect_identical(zuk_resolve_runtime_device("mps", "zulm"), "cpu"),
    "falling back"
  )
  withr::local_options(zuk.device = "cuda:1")
  expect_warning(zuk_resolve_runtime_device(NULL, "zulm"), "cuda:1")
  expect_error(zuk_resolve_runtime_device("gpu", "zulm"), class = "zuk_error_device")
})

test_that("a torch port keeps zuk_resolve_device()'s resolution", {
  expect_identical(zuk_resolve_runtime_device("cpu", "torch"), "cpu")
  expect_identical(
    zuk_resolve_runtime_device("auto", "torch"),
    zuk_resolve_device("auto")
  )
  expect_error(zuk_resolve_runtime_device("gpu", "torch"), class = "zuk_error_device")
})

test_that("a zulm port's weights are read by zulm, as arrays in its layout", {
  path <- withr::local_tempfile(fileext = ".safetensors")
  p <- zulm::zl_params()
  zulm::zl_param(p, "w", c(3L, 2L), init = zulm::zl_init_zeros())
  zulm::zl_param_set(p, "w", matrix(c(1, 2, 3, 4, 5, 6), 3L))
  zulm::zl_param(p, "b", 2L, init = zulm::zl_init_zeros())
  zulm::zl_param_set(p, "b", c(-1, 1))
  zulm::zl_save_safetensors(p, path)

  record <- list(model_id = "fixture/toto", revision = "abc", architecture = "toto2")
  # The torch loader is not reached: a zulm port never needs it.
  local_mocked_bindings(
    zuk_read_safetensors_metadata = function(...) stop("the torch loader was called")
  )
  state <- zuk_load_state_dict(path, record, list())
  expect_setequal(names(state), c("w", "b"))
  expect_false(any(vapply(state, inherits, logical(1), what = "torch_tensor")))
  expect_equal(unname(as.numeric(state$w)), c(1, 2, 3, 4, 5, 6))
  expect_identical(as.integer(dim(state$w)), c(3L, 2L))
  expect_equal(as.numeric(state$b), c(-1, 1))
})

test_that("a missing or corrupt zulm checkpoint is a checkpoint error", {
  record <- list(model_id = "fixture/toto", revision = "abc", architecture = "toto2")
  missing <- capture_zuk_error(
    zuk_load_state_dict(file.path(tempdir(), "absent.safetensors"), record, list())
  )
  expect_s3_class(missing, "zuk_error_checkpoint")
  expect_identical(missing$model_id, "fixture/toto")

  corrupt <- withr::local_tempfile(fileext = ".safetensors")
  writeBin(as.raw(c(0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x7b)), corrupt)
  error <- capture_zuk_error(zuk_load_state_dict(corrupt, record, list()))
  expect_s3_class(error, "zuk_error_checkpoint")
  expect_identical(error$tensor, "model.safetensors")
})
