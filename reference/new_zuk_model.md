# Construct a model handle

Construct a model handle

## Usage

``` r
new_zuk_model(
  architecture,
  config,
  capabilities,
  predict_fn,
  model_id = NA_character_,
  revision = NA_character_,
  device = config$device %||% "cpu",
  params = NULL,
  predict_batch_fn = NULL,
  contract_version = "1.0.0"
)
```

## Arguments

- architecture:

  Character scalar architecture key.

- config:

  Parsed configuration list (from `config.json` or synthesised for the
  stub).

- capabilities:

  A
  [`new_zuk_capabilities()`](https://pedrobtz.github.io/zutsfm/reference/new_zuk_capabilities.md)
  object.

- predict_fn:

  A function `function(context, h, quantile_levels)` that forecasts a
  single numeric series. `context` is the observed history (a numeric
  vector, oldest first); it returns a numeric matrix with `h` rows and
  `length(quantile_levels)` columns of predictive quantiles.

- model_id, revision:

  Provenance of the checkpoint.

- device:

  Resolved execution device attached to the handle.

- params:

  Optional opaque parameter/state object (e.g. a zulm parameter store);
  `NULL` for the weight-free stub.

- predict_batch_fn:

  Optional vectorised forward pass for true batched inference:
  `function(contexts, horizons, quantile_levels, device)` where
  `contexts`/`horizons` are lists aligned by series, returning a list of
  per-series quantile matrices. When `NULL`,
  [`zuk_run_batches()`](https://pedrobtz.github.io/zutsfm/reference/zuk_run_batches.md)
  falls back to looping `predict_fn`. Native architectures supply this;
  the stub does not.

- contract_version:

  The architecture-contract version this model was written against; see
  `?`[zuk-architecture-contract](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md).
  Defaults to `1.0.0`, the univariate contract every architecture
  implements. It is a claim about the *architecture*, not about the
  engine, and the engine cannot verify it — so it does not default to
  the newest version. Declare `1.1.0` or later only once the forward
  pass actually accepts a `groups` argument.

## Value

A `zuk_model` object.

## See also

`?`[zuk-architecture-contract](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md)
for the full specification, and
[`zuk_check_architecture()`](https://pedrobtz.github.io/zutsfm/reference/zuk_check_architecture.md)
to verify an implementation against it.

## Examples

``` r
# The smallest conforming architecture: forecast the last observed value,
# with a Gaussian spread across the requested quantile levels.
model <- new_zuk_model(
  architecture = "demo",
  config = list(),
  capabilities = new_zuk_capabilities("demo", max_context = 128L),
  predict_fn = function(context, h, quantile_levels) {
    if (length(context) == 0L) stop("empty context")
    last <- context[length(context)]
    outer(rep(last, h), stats::qnorm(quantile_levels), `+`)
  }
)
model
#> <zuk_model> demo
#> model_id: NA revision: NA
#> device: "cpu"
#> <zuk_capabilities>
#>   architecture:      demo
#>   max_context:       128        max_horizon: Inf
#>   quantiles:         native        levels: arbitrary
#>   multivariate:      FALSE        samples:   FALSE
#>   past_covariates:   FALSE        future_covariates: FALSE
#>   static_covariates: FALSE        fine_tunable: FALSE
#>   license:           NA
#> 
model$predict_fn(c(1, 2, 3), h = 2L, quantile_levels = c(0.1, 0.5, 0.9))
#>          [,1] [,2]     [,3]
#> [1,] 1.718448    3 4.281552
#> [2,] 1.718448    3 4.281552
```
