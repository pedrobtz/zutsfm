test_that("the pinned TimesFM state layout captures all names and parameters", {
  spec <- timesfm_expected_state_spec(timesfm_test_config())
  expect_length(spec, 232L)
  expect_identical(spec[["stacked_xf.0.attn.qkv_proj.weight"]], c(3840L, 1280L))
  expect_identical(
    spec[["output_projection_quantiles.output_layer.weight"]],
    c(10240L, 1280L)
  )
  expect_identical(spec[["tokenizer.hidden_layer.weight"]], c(1280L, 64L))
  expect_equal(sum(vapply(spec, prod, numeric(1))), 231289280)
})

test_that("the zulm store refuses a checkpoint that is not the pinned layout", {
  config <- timesfm_synthetic_config()
  weights <- timesfm_synthetic_weights(config)

  # zulm reads a row-major [out, in] tensor as the array c(in, out); one
  # stored the other way round is caught before anything is assigned.
  transposed <- weights
  transposed[["stacked_xf.0.attn.qkv_proj.weight"]] <-
    t(transposed[["stacked_xf.0.attn.qkv_proj.weight"]])
  error <- expect_error(timesfm_zulm_store(transposed, config), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "stacked_xf.0.attn.qkv_proj.weight")
  expect_s3_class(error, "zuk_error_internal")

  absent <- weights[names(weights) != "tokenizer.hidden_layer.bias"]
  error <- expect_error(timesfm_zulm_store(absent, config), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "tokenizer.hidden_layer.bias")

  extra <- c(weights, list(unexpected = 1))
  error <- expect_error(timesfm_zulm_store(extra, config), class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "unexpected")

  expect_error(timesfm_zulm_store(unname(weights), config), class = "zuk_error_checkpoint")
})

test_that("a checkpoint's weights are read by zulm, as arrays in its layout", {
  path <- withr::local_tempfile(fileext = ".safetensors")
  p <- zulm::zl_params()
  zulm::zl_param(p, "w", c(3L, 2L), init = zulm::zl_init_zeros())
  zulm::zl_param_set(p, "w", matrix(c(1, 2, 3, 4, 5, 6), 3L))
  zulm::zl_param(p, "b", 2L, init = zulm::zl_init_zeros())
  zulm::zl_param_set(p, "b", c(-1, 1))
  zulm::zl_save_safetensors(p, path)

  record <- list(model_id = "fixture/toto", revision = "abc", architecture = "toto2")
  state <- zuk_load_state_dict(path, record, list())
  expect_setequal(names(state), c("w", "b"))
  expect_true(all(vapply(state, is.numeric, logical(1))))
  expect_equal(unname(as.numeric(state$w)), c(1, 2, 3, 4, 5, 6))
  expect_identical(as.integer(dim(state$w)), c(3L, 2L))
  expect_equal(as.numeric(state$b), c(-1, 1))
})

test_that("missing and corrupt safetensors files are actionable checkpoint errors", {
  record <- list(model_id = "fixture/model", revision = "abc", architecture = "toto2")
  missing <- capture_zuk_error(
    zuk_load_state_dict(file.path(tempdir(), "absent.safetensors"), record, list())
  )
  expect_s3_class(missing, "zuk_error_checkpoint")
  expect_s3_class(missing, "zuk_error_internal")
  expect_identical(missing$model_id, "fixture/model")
  expect_identical(missing$tensor, "model.safetensors")

  # A header length far past the file, then a truncated header.
  corrupt <- withr::local_tempfile(fileext = ".safetensors")
  writeBin(as.raw(c(0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x7b)), corrupt)
  error <- capture_zuk_error(zuk_load_state_dict(corrupt, record, list()))
  expect_s3_class(error, "zuk_error_checkpoint")
  expect_identical(error$tensor, "model.safetensors")

  text <- withr::local_tempfile(fileext = ".safetensors")
  writeBin(charToRaw("not safetensors"), text)
  error <- capture_zuk_error(zuk_load_state_dict(text, record, list()))
  expect_s3_class(error, "zuk_error_checkpoint")
  expect_match(conditionMessage(error), "Could not load the checkpoint tensors")
})

test_that("the real pinned checkpoint loads through zulm when explicitly enabled", {
  skip_unless_checkpoint("timesfm")
  record <- zuk_catalogue_get("google/timesfm-2.5-200m-pytorch")
  paths <- vapply(record$manifest, function(file) {
    hfhub::hub_download(
      record$model_id,
      file,
      revision = record$revision,
      local_files_only = TRUE
    )
  }, character(1))
  names(paths) <- record$manifest
  config <- jsonlite_read(paths[["config.json"]])
  config$architecture <- normalize_architecture(config)
  state <- zuk_load_state_dict(paths[["model.safetensors"]], record, config)
  spec <- timesfm_expected_state_spec(config)
  expect_length(state, 232L)
  expect_setequal(names(state), names(spec))
  expect_true(all(vapply(state, is.numeric, logical(1))))
  expect_identical(as.integer(dim(state[["stacked_xf.0.attn.qkv_proj.weight"]])),
                   c(1280L, 3840L))
})
