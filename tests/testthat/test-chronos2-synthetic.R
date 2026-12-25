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
