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

test_that("a safetensors file loads to a complete named R torch state dict", {
  skip_if_no_torch()
  path <- tempfile(fileext = ".safetensors")
  safetensors::safe_save_file(
    list(
      "block.weight" = torch::torch_ones(c(2, 3)),
      "block.bias" = torch::torch_zeros(2)
    ),
    path
  )
  record <- list(model_id = "fixture/model", revision = "abc", architecture = "fixture")
  state <- zuk_load_state_dict(path, record, list())
  expect_setequal(names(state), c("block.weight", "block.bias"))
  expect_true(all(vapply(state, inherits, logical(1), what = "torch_tensor")))
})

test_that("missing and corrupt safetensors files are actionable checkpoint errors", {
  record <- list(model_id = "fixture/model", revision = "abc", architecture = "fixture")
  missing <- expect_error(
    zuk_read_safetensors_metadata(tempfile(), record),
    class = "zuk_error_checkpoint"
  )
  expect_identical(missing$model_id, "fixture/model")
  expect_identical(missing$tensor, "model.safetensors")

  corrupt <- tempfile(fileext = ".safetensors")
  writeBin(charToRaw("not safetensors"), corrupt)
  error <- expect_error(
    zuk_read_safetensors_metadata(corrupt, record),
    class = "zuk_error_checkpoint"
  )
  expect_match(conditionMessage(error), "header")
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
  # The torch loader is not reached: TimesFM runs on zulm.
  local_mocked_bindings(
    zuk_read_safetensors_metadata = function(...) stop("the torch loader was called")
  )
  state <- zuk_load_state_dict(paths[["model.safetensors"]], record, config)
  spec <- timesfm_expected_state_spec(config)
  expect_length(state, 232L)
  expect_setequal(names(state), names(spec))
  expect_false(any(vapply(state, inherits, logical(1), what = "torch_tensor")))
  expect_identical(as.integer(dim(state[["stacked_xf.0.attn.qkv_proj.weight"]])),
                   c(1280L, 3840L))
})
