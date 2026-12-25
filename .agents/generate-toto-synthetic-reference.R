# Generate tests/testthat/fixtures/toto/synthetic/cross_runtime.json: what
# the R torch Toto module computed on synthetic weights, frozen before
# roadmap Stage 11 deleted that module.
#
# The torch module passed parity against every official Toto fixture in
# Stage 5, so its output is an oracle for weights no official fixture
# covers. The zulm port is compared against it in test-toto-synthetic.R on
# every R CMD check leg, without torch.
#
# It cannot be rerun on main: R/toto-module.R and R/toto-inference.R are
# gone. Check out the commit recorded in the fixture's `source_commit`, the
# last with the torch module, then, with torch and LibTorch installed:
#
#   Rscript .agents/generate-toto-synthetic-reference.R
#
# The weights are not committed. toto_synthetic_weights() regenerates them
# from a seed with R's default generators, which are stable across
# platforms and R versions, so the fixture records the seed and the scale.

pkgload::load_all(".", quiet = TRUE)
source("tests/testthat/helper-toto.R")

seed <- 20260904L
sd <- 1
config <- toto_synthetic_config()
weights <- toto_synthetic_weights(config, seed = seed, sd = sd)

# The arrays are in zulm's layout, c(in, out); torch's is [out, in]. The
# residual gains are 0-dimension tensors in the module.
shapes <- toto_synthetic_shapes(config)
tensors <- lapply(names(weights), function(name) {
  w <- weights[[name]]
  if (!length(shapes[[name]])) {
    return(torch::torch_scalar_tensor(w, dtype = torch::torch_float32()))
  }
  if (length(dim(w)) > 1L) w <- aperm(w)
  torch::torch_tensor(w, dtype = torch::torch_float32())
})
names(tensors) <- names(weights)

module <- toto_module(config)
toto_load_module_weights(module, tensors, config)
module$eval()
full <- config
full$quantiles <- seq(0.1, 0.9, by = 0.1)
full$context_length <- toto_context_length(full)

levels <- seq(0.1, 0.9, by = 0.1)
long <- 100 + 0.5 * seq_len(200) + 10 * sin(seq_len(200) * 2 * pi / 24)
short <- 50 - 0.2 * seq_len(73) + 4 * cos(seq_len(73) * 2 * pi / 12)
contexts <- list(long, short, -long)
horizons <- c(12L, 40L, 7L)
expected <- toto_predict_batch(module, contexts, horizons, levels, full, "cpu")

fixture <- list(
  schema_version = 1L,
  name = "cross_runtime",
  source_commit = system2("git", c("rev-parse", "HEAD"), stdout = TRUE),
  reference = list(
    runtime = "R torch module (R/toto-module.R)",
    torch = as.character(utils::packageVersion("torch")),
    weights = list(helper = "toto_synthetic_weights()", seed = seed, sd = sd)
  ),
  contexts = c("long", "short", "-long"),
  horizons = horizons,
  quantile_levels = levels,
  # One h x q matrix per series, row-major.
  expected_quantiles = lapply(expected, function(m) unname(split(m, row(m)))),
  atol = 1e-4,
  rtol = 1e-5
)
dir <- file.path("tests", "testthat", "fixtures", "toto", "synthetic")
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
jsonlite::write_json(fixture, file.path(dir, "cross_runtime.json"),
                     auto_unbox = TRUE, digits = NA, pretty = FALSE)
