# Which checkpoint-backed tests may run.
#
# `ZUK_RUN_CHECKPOINT_TEST` was all-or-nothing, which meant the cheapest useful
# tier was also the most expensive one: exercising Toto's 16 MB checkpoint
# pulled TimesFM's 925 MB and Chronos-2's 478 MB with it. Naming architectures
# lets CI run real-checkpoint parity on every push for the small model and
# reserve the full 1.5 GB for main. `chronos2` covers both Chronos-2
# checkpoints, 590 MB together.
#
#   ZUK_RUN_CHECKPOINT_TEST=true            every checkpoint
#   ZUK_RUN_CHECKPOINT_TEST=toto2           just Toto
#   ZUK_RUN_CHECKPOINT_TEST=toto2,chronos2  those two
#   unset                                    none
#
# Parsed leniently, since it is typed by hand: `TRUE` means `true`, and
# `true,toto2` enables everything rather than reducing to Toto.
checkpoint_tests_enabled <- function(architecture) {
  requested <- trimws(strsplit(
    tolower(Sys.getenv("ZUK_RUN_CHECKPOINT_TEST")), ",", fixed = TRUE
  )[[1]])
  requested <- requested[nzchar(requested)]
  if (!length(requested)) return(FALSE)
  "true" %in% requested || tolower(architecture) %in% requested
}

skip_unless_checkpoint <- function(architecture) {
  testthat::skip_if_not(
    checkpoint_tests_enabled(architecture),
    sprintf("Set ZUK_RUN_CHECKPOINT_TEST=%s to run %s checkpoint tests.",
            architecture, architecture)
  )
}
