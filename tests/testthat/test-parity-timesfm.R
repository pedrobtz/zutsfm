# Numerical-parity harness for the native TimesFM port, on zulm since Stage
# 10: fixed inputs against the reference implementation's outputs, committed
# as data so CI needs neither Python nor LibTorch. Two fixtures run past one
# 128-value block, so they replay the autoregressive decode through the
# key-value cache; see fixtures/README.md for why their reference ran in
# float64.

test_that("native TimesFM matches the reference on golden fixtures", {
  skip_unless_checkpoint("timesfm")
  skip_if_not_installed("jsonlite")
  dir <- testthat::test_path("fixtures", "timesfm")
  skip_if_not(dir.exists(dir) && length(list.files(dir, pattern = "\\.json$")) > 0,
              "No TimesFM golden fixtures yet; generate them per fixtures/README.md.")
  record <- zuk_catalogue_get("google/timesfm-2.5-200m-pytorch")
  skip_if_not(
    identical(record$state, "supported"),
    "TimesFM fixtures exist, but native inference has not passed the support gates."
  )

  # The fixtures are CPU reference outputs, and zulm runs on the CPU only.
  model <- zuk_pretrained(
    "google/timesfm-2.5-200m-pytorch",
    revision = record$revision,
    device = "cpu"
  )

  files <- list.files(dir, pattern = "\\.json$", full.names = TRUE)
  # Every fixture, the two decoding ones included, must be replayed.
  expect_gte(length(files), 7L)
  for (f in files) {
    fx <- jsonlite::fromJSON(f, simplifyVector = FALSE)
    contexts <- lapply(fx$context_files, function(file) {
      path <- file.path(dir, file)
      readBin(
        path, "numeric", n = unname(file.info(path)$size) %/% 4L,
        size = 4L, endian = "little"
      )
    })
    levels <- as.numeric(fx$quantile_levels)
    h <- as.integer(fx$horizon)
    actual <- model$predict_batch_fn(
      contexts, rep(h, length(contexts)), levels, device = "cpu"
    )
    expected <- array(
      unlist(fx$expected_quantiles),
      dim = c(length(levels), h, length(contexts))
    )
    expected <- aperm(expected, c(3, 2, 1))
    for (i in seq_along(actual)) {
      expect_close_f32(
        unname(actual[[i]]), unname(expected[i, , ]),
        atol = fx$atol, rtol = fx$rtol
      )
    }
  }
})

test_that("real TimesFM is conforming, deterministic, and silent", {
  skip_unless_checkpoint("timesfm")
  model <- zuk_pretrained(
    "google/timesfm-2.5-200m-pytorch", device = "cpu"
  )
  context <- readBin(
    testthat::test_path("fixtures", "timesfm", "typical-context-1.f32"),
    "numeric", n = 96L, size = 4L, endian = "little"
  )
  first <- expect_silent(model$predict_fn(context, 6L, c(0.1, 0.5, 0.9)))
  second <- expect_silent(model$predict_fn(context, 6L, c(0.1, 0.5, 0.9)))
  expect_identical(first, second)
  multi_block <- expect_silent(
    model$predict_fn(context, 129L, c(0.1, 0.5, 0.9))
  )
  expect_identical(dim(multi_block), c(129L, 3L))
  expect_true(all(is.finite(multi_block)))
  expect_true(all(apply(multi_block, 1L, function(row) all(diff(row) >= 0))))
  device_error <- expect_error(
    model$predict_batch_fn(list(context), 2L, c(0.1, 0.5, 0.9), "cuda"),
    class = "zuk_error_device"
  )
  expect_identical(device_error$resolved_device, "cpu")

  # Every trained level at once, spelled the way the catalogue advertises them.
  # seq() and the config's literals differ at 0.3 and 0.7, so an exact match
  # here would silently produce NA columns.
  advertised <- zuk_models()$quantile_levels[[1]]
  all_levels <- expect_silent(model$predict_fn(context, 6L, advertised))
  expect_identical(dim(all_levels), c(6L, 9L))
  expect_true(all(is.finite(all_levels)))
  expect_true(all(apply(all_levels, 1L, function(row) all(diff(row) >= 0))))
  # The median column must agree with the three-level request that shares it.
  expect_equal(all_levels[, 5L], first[, 2L])

  unsupported <- expect_error(
    model$predict_fn(context, 6L, c(0.05, 0.5)),
    class = "zuk_error_quantile_levels"
  )
  expect_equal(unsupported$supported, seq(0.1, 0.9, by = 0.1))

  # A forecast may not depend on which series share its batch. Asserted within
  # the float32 budget, not bit-exactly: the batch dimension changes the shapes
  # BLAS reduces over, which moves results by a couple of ulps on some
  # architectures. The regression this guards against --- truncating every series
  # to the batch's longest horizon --- would drop hundreds of observations of
  # context and move the forecast by orders of magnitude more than that.
  solo <- model$predict_batch_fn(list(context), 6L, c(0.1, 0.5, 0.9), "cpu")
  mixed <- model$predict_batch_fn(
    list(context, context), c(6L, 512L), c(0.1, 0.5, 0.9), "cpu"
  )
  expect_close_f32(mixed[[1]], solo[[1]])
  # The same through the decode, for a series with whole patches of padding:
  # the case no fixture can pin, since the reference returns NaN for it. Its
  # 20 values sit beside 96, so 76 of its positions are padding.
  short <- context[77:96]
  padded <- model$predict_batch_fn(list(context, short), c(200L, 200L), c(0.1, 0.5, 0.9), "cpu")
  alone <- model$predict_fn(short, 200L, c(0.1, 0.5, 0.9))
  expect_true(all(is.finite(padded[[2]])))
  expect_close_f32(padded[[2]], alone)
  report <- zuk_check_architecture(
    function(config, weights) model,
    context = context,
    tolerance = 1e-4,
    error = FALSE
  )
  expect_true(all(report$ok, na.rm = TRUE))
})
