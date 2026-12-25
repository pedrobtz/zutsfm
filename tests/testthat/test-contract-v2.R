# Grouped inputs, contract 1.1. The engine half: what an architecture receives,
# what it must declare first, and that contract-1.0 architectures are untouched.

test_that("a grouped request returns one matrix per target row", {
  seen <- NULL
  model <- grouped_model(record = function(g) seen <<- g)
  groups <- list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                 future = list(NULL, NULL, rep(9, 6)))

  out <- zuk_run_batches(model, three_series(), rep(6L, 3), levels3, groups = groups)

  expect_length(out, 1L)
  expect_identical(dim(out[[1]]), c(6L, 3L))
  # The architecture sees every row, including the covariates it conditions on.
  expect_length(seen$id, 3L)
  expect_identical(seen$target, c(TRUE, FALSE, FALSE))
  expect_equal(seen$future[[3]], rep(9, 6))
})

test_that("contract 1.0 architectures are untouched", {
  model <- zuk_pretrained("stub")
  on.exit(zuk_unload("stub"), add = TRUE)

  # The default is 1.0.0, not the engine's version: the stamp is a claim about
  # the architecture, and over-claiming would hand it an argument it cannot take.
  expect_identical(model$contract_version, package_version("1.0.0"))
  expect_false(zuk_supports_groups(model))

  out <- zuk_run_batches(model, three_series(), rep(6L, 3), levels3)
  expect_length(out, 3L)

  # Asking a univariate model for a grouped task is a request to change, or a
  # reason to pick another model, not a defect in the architecture.
  error <- expect_error(
    zuk_run_batches(model, three_series(), rep(6L, 3), levels3,
                    groups = list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                                  future = vector("list", 3))),
    class = "zuk_error_capability"
  )
  expect_s3_class(error, "zuk_error_recoverable")
  expect_identical(error$capability, "groups")
})

test_that("grouped capabilities require a contract 1.1 architecture", {
  expect_error(
    new_zuk_model("d", list(), grouped_caps(multivariate = TRUE),
                  function(context, h, quantile_levels) matrix(0, h, 1L)),
    class = "zuk_error_contract"
  )
  expect_s3_class(
    new_zuk_model("d", list(), grouped_caps(multivariate = TRUE),
                  function(context, h, quantile_levels) matrix(0, h, 1L),
                  contract_version = "1.1.0"),
    "zuk_model"
  )
})

test_that("channels with no execution path stay refused at every version", {
  expect_error(grouped_caps(samples = TRUE), class = "zuk_error_contract")
  expect_error(grouped_caps(static_covariates = TRUE), class = "zuk_error_contract")
  expect_error(grouped_caps(fine_tunable = TRUE), class = "zuk_error_contract")
})

test_that("the batch boundary refuses undeclared and malformed tasks", {
  refuse <- function(caps, groups, horizons = rep(6L, 3)) {
    expect_error(
      zuk_run_batches(grouped_model(caps), three_series(), horizons, levels3,
                      groups = groups),
      class = "zuk_error_capability"
    )
  }
  full <- grouped_caps(multivariate = TRUE, past_covariates = TRUE,
                       future_covariates = TRUE)
  univariate <- grouped_caps(past_covariates = TRUE)

  refuse(univariate, list(id = c(1, 1, 1), target = c(TRUE, TRUE, FALSE),
                          future = vector("list", 3)))
  refuse(univariate, list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                          future = list(NULL, NULL, rep(9, 6))))
  refuse(full, list(id = c(1, 2, 2), target = c(TRUE, FALSE, FALSE),
                    future = vector("list", 3)))
  refuse(full, list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                    future = list(NULL, NULL, rep(9, 3))))
  refuse(full, list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                    future = list(rep(9, 6), NULL, NULL)))
  refuse(full, list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                    future = vector("list", 3)),
         horizons = c(6L, 4L, 6L))
  refuse(full, list(id = c(1, 1), target = c(TRUE, FALSE), future = vector("list", 2)))
})

test_that("a grouped task refuses an NA after a row's first observation", {
  seen <- NULL
  model <- grouped_model(record = function(g) seen <<- g)
  groups <- list(id = c(1, 1, 2, 2), target = c(TRUE, FALSE, TRUE, FALSE),
                 future = vector("list", 4))
  series <- function() {
    list(a = as.numeric(1:20), b = as.numeric(101:120),
         c = as.numeric(201:220), d = as.numeric(301:320))
  }
  refuse <- function(contexts) {
    error <- expect_error(
      zuk_run_batches(model, contexts, rep(6L, 4), levels3, groups = groups),
      class = "zuk_error_capability"
    )
    expect_s3_class(error, "zuk_error_recoverable")
    expect_identical(error$capability, "context")
  }

  # Rows are aligned on their last value, so dropping an interior NA would
  # shift a row's earlier values against the rest of its task.
  interior_target <- series()
  interior_target$c[5] <- NA
  refuse(interior_target)
  interior_covariate <- series()
  interior_covariate$b[[3]] <- NA
  refuse(interior_covariate)
  trailing <- series()
  trailing$d[20] <- NA
  refuse(trailing)
  expect_null(seen)

  # Leading NA keep the alignment, so they are still omitted.
  leading <- series()
  leading$b[1:3] <- NA
  leading$c[1] <- NA
  out <- zuk_run_batches(model, leading, rep(6L, 4), levels3, groups = groups)
  expect_length(out, 2L)
  expect_length(seen$id, 4L)

  # One series forecast alone keeps the recorded rule: an interior NA is
  # omitted, on a contract-1.1 architecture as on any other.
  alone <- series()["a"]
  alone$a[5] <- NA
  expect_length(zuk_run_batches(model, alone, 6L, levels3), 1L)
  # So does a one-row task, which has no other row to misalign against.
  single <- series()[c("a", "c")]
  single$a[5] <- NA
  out <- zuk_run_batches(model, single, rep(6L, 2), levels3,
                         groups = list(id = c(1, 2), target = c(TRUE, TRUE)))
  expect_length(out, 2L)
  expect_identical(seen$id, c("1", "2"))
})

test_that("grouped chunks hold whole tasks either side of the row budget", {
  calls <- list()
  contexts <- stats::setNames(
    lapply(1:6, function(i) as.numeric(seq_len(20) + i * 10)), letters[1:6]
  )
  model <- grouped_model(record = function(g) calls[[length(calls) + 1L]] <<- unique(g$id))
  groups <- list(id = c(1, 1, 1, 2, 2, 2),
                 target = c(TRUE, FALSE, FALSE, TRUE, FALSE, FALSE),
                 future = vector("list", 6))

  # Two three-row tasks: a budget of five rows fits one task per call, six
  # fits both exactly, and seven fits both with room to spare.
  expected <- list("5" = list("1", "2"), "6" = list(c("1", "2")),
                   "7" = list(c("1", "2")))
  for (size in names(expected)) {
    calls <- list()
    out <- zuk_run_batches(model, contexts, rep(6L, 6), levels3,
                           batch_size = as.integer(size), groups = groups)
    expect_identical(calls, expected[[size]])
    expect_length(out, 2L)
  }
})

test_that("a task is never split across batches", {
  tasks <- NULL
  contexts <- stats::setNames(
    lapply(1:6, function(i) as.numeric(seq_len(20) + i * 10)), letters[1:6]
  )
  model <- grouped_model(record = function(g) tasks <<- c(tasks, length(unique(g$id))))
  groups <- list(id = c(1, 1, 1, 2, 2, 2),
                 target = c(TRUE, FALSE, FALSE, TRUE, FALSE, FALSE),
                 future = vector("list", 6))

  out <- zuk_run_batches(model, contexts, rep(6L, 6), levels3,
                         batch_size = 4L, groups = groups)

  # Two three-row tasks with a budget of four rows: one task per call, never a
  # split one, because a task's rows are attended together.
  expect_identical(tasks, c(1L, 1L))
  expect_length(out, 2L)
})

test_that("covariate rows need a batch forward pass", {
  loop_only <- new_zuk_model(
    "grouped", list(), grouped_caps(past_covariates = TRUE),
    predict_fn = function(context, h, quantile_levels) {
      matrix(0, h, length(quantile_levels))
    },
    contract_version = "1.1.0"
  )
  expect_error(
    zuk_run_batches(loop_only, three_series(), rep(6L, 3), levels3,
                    groups = list(id = c(1, 1, 1), target = c(TRUE, FALSE, FALSE),
                                  future = vector("list", 3))),
    class = "zuk_error_contract"
  )
})
