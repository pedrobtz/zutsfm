test_that("the checkpoint tier names architectures, case-insensitively", {
  enabled <- function(value, architecture) {
    withr::with_envvar(
      c(ZUK_RUN_CHECKPOINT_TEST = value),
      checkpoint_tests_enabled(architecture)
    )
  }

  expect_false(enabled("", "toto2"))
  expect_false(enabled(" , ", "toto2"))
  expect_true(enabled("true", "timesfm"))
  expect_true(enabled("TRUE", "timesfm"))
  expect_true(enabled("toto2", "toto2"))
  expect_false(enabled("toto2", "chronos2"))
  expect_true(enabled("toto2, chronos2", "chronos2"))
  # `true` anywhere in the list enables every tier, rather than the list
  # reducing to the architectures it also names.
  expect_true(enabled("true,toto2", "timesfm"))
})
