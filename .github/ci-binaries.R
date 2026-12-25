# pre-install for the R-devel Linux legs (r-actions README, "pre-install"),
# run by R-CMD-check.yaml before the dependency install. Copied from
# zuprima's tools/ci-binaries.R, widened from the Suggests to the Imports.
#
# No repository those jobs use carries R-devel binaries, so every
# dependency is built from source there. In the clang23 image that fails
# outright: quadprog, a Fortran dependency of the forecasting Suggests, is
# compiled by flang-new-23 with gfortran's flags (-msse2, -mfpmath=sse,
# -fvisibility=hidden), which flang rejects (compare r-actions#157). zutsfm
# has no compiled code of its own, so taking its dependencies as
# cran.r-universe.dev binaries loses nothing the check is for.
#
# So: install the Imports, Suggests and rcmdcheck, with their dependencies,
# as cran.r-universe.dev binaries for this R and distribution; take pandoc
# (which the vignette build needs) from its GitHub release; and, only when
# every one of those packages then loads, turn pak's system-package step off
# for the rest of the job (PKG_SYSREQS=false in GITHUB_ENV). pak keeps an
# installed package that satisfies DESCRIPTION, so the install that follows
# builds nothing. Any failure here leaves the job as it was without this
# script.

if (
  R.version$status != "Under development (unstable)" ||
    Sys.info()[["sysname"]] != "Linux"
) {
  quit(save = "no")
}

pandoc_version <- "3.14"

os <- readLines("/etc/os-release")
codename <- sub(".*=", "", grep("^VERSION_CODENAME=", os, value = TRUE))
if (length(codename) != 1 || !nzchar(codename)) {
  quit(save = "no")
}
minor <- paste(R.version$major, sub("[.].*", "", R.version$minor), sep = ".")
repo <- sprintf(
  "https://cran.r-universe.dev/bin/linux/%s-%s/%s/",
  codename,
  R.version$arch,
  minor
)
available <- tryCatch(
  utils::available.packages(repos = repo),
  error = function(e) NULL
)
if (is.null(available) || nrow(available) == 0) {
  cat("no binaries at", repo, "; leaving the Suggests to the source install\n")
  quit(save = "no")
}

fields <- read.dcf("DESCRIPTION", fields = c("Imports", "Suggests"))
deps <- unlist(strsplit(fields[!is.na(fields)], ","))
deps <- trimws(sub("\\(.*", "", deps))
wanted <- c(deps[nzchar(deps)], "rcmdcheck")
binaries <- intersect(wanted, rownames(available))
cat("binaries from", repo, "for:", binaries, "\n")
utils::install.packages(binaries, repos = repo, available = available)

loads <- vapply(
  binaries,
  function(p) {
    ok <- requireNamespace(p, quietly = TRUE)
    if (!ok) {
      cat("does not load:", p, "\n")
    }
    ok
  },
  logical(1)
)

has_pandoc <- nzchar(Sys.which("pandoc"))
if (!has_pandoc) {
  url <- sprintf(
    "https://github.com/jgm/pandoc/releases/download/%s/pandoc-%s-linux-amd64.tar.gz",
    pandoc_version,
    pandoc_version
  )
  archive <- tempfile(fileext = ".tar.gz")
  has_pandoc <- tryCatch(
    {
      options(timeout = 300)
      utils::download.file(url, archive, mode = "wb", quiet = TRUE)
      status <- system2(
        "tar",
        c("-xzf", archive, "-C", "/usr/local", "--strip-components=1")
      )
      status == 0 && nzchar(Sys.which("pandoc"))
    },
    error = function(e) FALSE,
    warning = function(w) FALSE
  )
  cat("pandoc", pandoc_version, "from GitHub:", has_pandoc, "\n")
}

env_file <- Sys.getenv("GITHUB_ENV")
if (
  all(loads) && setequal(binaries, wanted) && has_pandoc && nzchar(env_file)
) {
  cat("PKG_SYSREQS=false\n", file = env_file, append = TRUE)
  cat("every package loads and pandoc is in place: pak's apt step is off\n")
} else {
  cat("leaving pak's system-package step on\n")
}
