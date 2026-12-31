# Run a model over many series in batches

Omits missing values, truncates each context to the model's
`max_context`, then evaluates the model. A context whose last value is
missing is refused, since a forecast is dated from the last row. Returns
a list, aligned to `contexts`, of `h x length(quantile_levels)`
predictive-quantile matrices.

## Usage

``` r
zuk_run_batches(
  model,
  contexts,
  horizons,
  quantile_levels,
  batch_size = NULL,
  device = NULL,
  groups = NULL
)
```

## Arguments

- model:

  A `zuk_model`.

- contexts:

  A list of numeric context vectors (oldest first).

- horizons:

  A list/vector of per-series integer horizons.

- quantile_levels:

  Numeric vector of quantile levels.

- batch_size:

  Series per batch for vectorised models; defaults to
  `getOption("zuk.batch_size", 64L)`.

- device:

  Device string; resolved via
  [`zuk_resolve_device()`](https://pedrobtz.github.io/zutsfm/reference/zuk_resolve_device.md).

- groups:

  Optional grouped-input record for architectures written against
  contract 1.1 or later: a list of `id`, `target`, and `future`, each
  with one entry per context. See
  `?`[zuk-architecture-contract](https://pedrobtz.github.io/zutsfm/reference/zuk-architecture-contract.md).
  When supplied, one matrix is returned per **target** row; when `NULL`,
  every row is a target and the result aligns to `contexts` as it always
  has.

## Value

A list of quantile matrices.

## Examples

``` r
model <- zuk_pretrained("stub")

# Two series of different lengths, each with its own horizon.
quantiles <- zuk_run_batches(
  model,
  contexts = list(cumsum(rep(1, 40)), cumsum(rep(2, 25))),
  horizons = c(3L, 5L),
  quantile_levels = c(0.1, 0.5, 0.9)
)
lengths(quantiles)
#> [1]  9 15
quantiles[[1]]
#>          [,1] [,2]     [,3]
#> [1,] 39.99995   40 40.00005
#> [2,] 39.99993   40 40.00007
#> [3,] 39.99991   40 40.00009

zuk_unload("stub")
```
