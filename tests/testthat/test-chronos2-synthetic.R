# Structural invariants of the native Chronos-2 port, on reduced synthetic
# weights so they run without either checkpoint. Numerical parity against
# the pinned reference is a separate gate; see test-parity-chronos2.R. The
# helpers, and why the model is reduced, are in helper-chronos2.R.

test_that("the synthetic weights cover the weight map exactly", {
  config <- chronos2_synthetic_config()
  map <- chronos2_weight_map(config)
  weights <- chronos2_synthetic_weights(config)

  # 14 tensors outside the blocks and 13 in each block.
  expect_length(map, 14L + 13L * as.integer(config$num_layers))
  expect_setequal(names(weights), names(map))
  expect_identical(anyDuplicated(names(map)), 0L)
  expect_identical(anyDuplicated(unname(map)), 0L)
  # What the store holds is named by the map, so nothing is left unset.
  model <- chronos2_synthetic_model(config, weights)
  expect_s3_class(model, "zuk_model")
  expect_identical(model$architecture, "chronos2")
})

test_that("a missing, an extra or an unnamed tensor is refused", {
  config <- chronos2_synthetic_config()
  weights <- chronos2_synthetic_weights(config)

  missing <- weights
  missing[["encoder.block.1.layer.2.mlp.wo.weight"]] <- NULL
  error <- expect_error(chronos2_synthetic_model(config, missing),
                        class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "encoder.block.1.layer.2.mlp.wo.weight")

  extra <- c(weights, list("encoder.block.2.layer.0.layer_norm.weight" = rep(1, 24L)))
  error <- expect_error(chronos2_synthetic_model(config, extra),
                        class = "zuk_error_checkpoint")
  expect_identical(error$tensor, "encoder.block.2.layer.0.layer_norm.weight")

  # One tensor with no name, and a state dict with no names at all.
  expect_error(chronos2_synthetic_model(config, c(weights, list(rep(1, 24L)))),
               class = "zuk_error_checkpoint")
  expect_error(chronos2_synthetic_model(config, unname(weights)),
               class = "zuk_error_checkpoint")
  expect_error(chronos2_synthetic_model(config, NULL), class = "zuk_error_checkpoint")
})

test_that("a grouped batch matches each task forecast alone", {
  model <- chronos2_synthetic_model()
  levels <- model$capabilities$quantile_levels
  long <- 100 + 0.5 * seq_len(200) + 10 * sin(seq_len(200) * 2 * pi / 24)
  short <- 50 - 0.2 * seq_len(73) + 4 * cos(seq_len(73) * 2 * pi / 12)
  driver <- 10 + sin(seq_len(120) * 2 * pi / 24)

  # Task "a" holds two targets and a covariate with a known future; task "b"
  # is one series. Unequal lengths are the point: every row is left-padded to
  # the batch width, and the padding must stay out of both attention passes.
  contexts <- list(long, short, driver, -long)
  groups <- list(id = c("a", "a", "a", "b"), target = c(TRUE, TRUE, FALSE, TRUE),
                 future = list(NULL, NULL, 10 + sin(121:132 * 2 * pi / 24), NULL))
  batched <- model$predict_batch_fn(contexts, rep(12L, 4L), levels,
                                    device = "cpu", groups = groups)
  expect_length(batched, 3L)

  task_a <- model$predict_batch_fn(contexts[1:3], rep(12L, 3L), levels, device = "cpu",
                                   groups = subset_groups(groups, 1:3))
  task_b <- model$predict_batch_fn(contexts[4], 12L, levels, device = "cpu",
                                   groups = subset_groups(groups, 4L))
  alone <- c(task_a, task_b)
  for (i in seq_along(alone)) {
    expect_identical(dim(batched[[i]]), c(12L, length(levels)))
    expect_equal(batched[[i]], alone[[i]], tolerance = 1e-5)
  }
  # And the rows of a task do inform one another: the batch path agreeing
  # with itself is no evidence if the group pass attends to nothing.
  first_alone <- model$predict_batch_fn(contexts[1], 12L, levels, device = "cpu",
                                        groups = subset_groups(groups, 1L))[[1]]
  expect_gt(max(abs(first_alone - batched[[1]])), 1e-2)
})

test_that("a tensor of the wrong shape is refused before it is stored", {
  config <- chronos2_synthetic_config()
  weights <- chronos2_synthetic_weights(config)
  name <- "encoder.block.0.layer.0.self_attention.q.weight"  # [16, 24]

  broken <- list(
    transposed = t(weights[[name]]),
    short_row = weights[[name]][, -1L],
    flat = as.numeric(weights[[name]])
  )
  for (case in names(broken)) {
    w <- weights
    w[[name]] <- broken[[case]]
    error <- expect_error(chronos2_synthetic_model(config, w),
                          class = "zuk_error_checkpoint", info = case)
    expect_identical(error$tensor, name, info = case)
    expect_identical(error$expected$shape, c(16L, 24L), info = case)
  }
  # A 1-d tensor given as a matrix, and values that are not numbers.
  w <- weights
  w[["encoder.final_layer_norm.weight"]] <- matrix(w[["encoder.final_layer_norm.weight"]], 1L)
  expect_error(chronos2_synthetic_model(config, w), class = "zuk_error_checkpoint")
  w <- weights
  w[["shared.weight"]] <- array("1", dim(w[["shared.weight"]]))
  expect_error(chronos2_synthetic_model(config, w), class = "zuk_error_checkpoint")
})

test_that("the store's expected shapes agree with an independent account", {
  # chronos2_synthetic_shapes() is written out in the helper, not derived from
  # R/chronos2-state.R, so a layout error in either shows here.
  config <- chronos2_synthetic_config()
  flat <- utils::modifyList(config[names(config) != "chronos_config"],
                            config$chronos_config)
  spec <- chronos2_expected_state_spec(flat)
  shapes <- chronos2_synthetic_shapes(config)
  expect_setequal(names(spec), names(chronos2_weight_map(flat)))
  expect_identical(lapply(spec[names(shapes)], as.integer), shapes)
})

test_that("crossing quantile heads are repaired before levels are selected", {
  # Random heads cross on almost every step, as the trained ones do on
  # intermittent series (#52): the repair must hold for any weights.
  model <- chronos2_synthetic_model()
  history <- chronos2_intermittent_history()
  fc <- forecast(model, history, h = 64L, index = "t", target = "y")
  three <- unname(as.matrix(attr(fc, "quantiles")))
  expect_identical(dim(three), c(64L, 3L))
  expect_true(all(is.finite(three)))
  expect_true(all(three[, 1] <= three[, 2] & three[, 2] <= three[, 3]))

  # Sorting is over the whole trained grid, then the requested channels are
  # taken from it: sorting only the three selected would give other values.
  levels <- model$capabilities$quantile_levels
  all_levels <- model$predict_fn(history$y, 64L, levels)
  expect_true(all(apply(all_levels, 1L, function(row) all(diff(row) >= 0))))
  columns <- zuk_match_quantile_levels(c(0.1, 0.5, 0.9), levels)
  expect_identical(three, all_levels[, columns])
})

test_that("a forecast does not depend on its neighbours' horizons", {
  # The encoder is bidirectional, so every future patch a row carries changes
  # its forecast: a batch must not give a short horizon the patches of the
  # longest one (#56). The same holds for whole tasks.
  model <- chronos2_synthetic_model()
  levels <- c(0.1, 0.5, 0.9)
  long <- 100 + 0.5 * seq_len(200) + 10 * sin(seq_len(200) * 2 * pi / 24)
  short <- 50 - 0.2 * seq_len(73) + 4 * cos(seq_len(73) * 2 * pi / 12)

  alone <- zuk_run_batches(model, list(long), 12L, levels)[[1]]
  beside <- zuk_run_batches(model, list(long, short), c(12L, 300L), levels)
  expect_equal(beside[[1]], alone, tolerance = 1e-5)
  expect_equal(beside[[2]], zuk_run_batches(model, list(short), 300L, levels)[[1]],
               tolerance = 1e-5)

  # Task "a" (two rows, h = 12) beside task "b" (one row, h = 40), with the
  # tasks interleaved so that splitting must keep each task whole.
  groups <- list(id = c("a", "b", "a"), target = c(TRUE, TRUE, FALSE),
                 future = list(NULL, NULL, NULL))
  contexts <- list(long, -long, short)
  together <- zuk_run_batches(model, contexts, c(12L, 40L, 12L), levels,
                              groups = groups)
  task_a <- zuk_run_batches(model, contexts[c(1, 3)], c(12L, 12L), levels,
                            groups = subset_groups(groups, c(1L, 3L)))
  task_b <- zuk_run_batches(model, contexts[2], 40L, levels,
                            groups = subset_groups(groups, 2L))
  expect_length(together, 2L)
  expect_equal(together[[1]], task_a[[1]], tolerance = 1e-5)
  expect_equal(together[[2]], task_b[[1]], tolerance = 1e-5)
})

test_that("the handle keeps no copy of the double-precision weights", {
  # The store holds float32 copies; a live `weights` binding in the closures
  # kept the 213 MB doubles of chronos-2-small resident beside them (#60).
  model <- chronos2_synthetic_model()
  for (fn in list(model$predict_fn, model$predict_batch_fn)) {
    expect_null(environment(fn)$weights)
  }
})

test_that("a chronos_config that is not a JSON object is a checkpoint error", {
  # As config.json would parse them: a string, a number, an array, and an
  # array of objects (#61). Each failed in modifyList() before.
  config <- chronos2_synthetic_config()
  weights <- chronos2_synthetic_weights(config)
  for (value in list("str", 3, c(1, 2), data.frame(a = 1))) {
    bad <- config
    bad$chronos_config <- value
    error <- expect_error(chronos2_constructor(bad, weights),
                          class = "zuk_error_checkpoint", info = class(value)[[1]])
    expect_identical(error$tensor, "config.json")
  }
})
