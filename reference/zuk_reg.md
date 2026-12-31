# A parsnip specification for time-series foundation models

A parsnip specification for time-series foundation models

## Usage

``` r
zuk_reg(mode = "regression", engine = "zutsfm", context_length = NULL)
```

## Arguments

- mode:

  Only `"regression"` is supported.

- engine:

  The engine (only `"zutsfm"`).

- context_length:

  Optional context length (tunable).

## Value

A parsnip `model_spec`.

## Details

Model-specific settings are supplied through
`set_engine("zutsfm", ...)`: `model_id` (required; use `"stub"` for the
executable test fixture), `revision`, `index` (time column), `id`
(series column), and `quantile_levels`.

## Inside a workflow

`index` and `id` name columns the engine reads from the data it is
handed, so both have to survive the workflow's preprocessor.
`add_formula()` keeps only the terms in the formula, which silently
drops the series id and makes the fit fail on a missing column. Use
`add_variables()`, which passes the named columns through untouched:

    workflow() |>
      add_variables(outcomes = sales, predictors = c(month, store)) |>
      add_model(spec)

A formula listing every needed column (`sales ~ month + store`) works
too.

## Examples

``` r
spec <- zuk_reg(context_length = 512) |>
  parsnip::set_engine("zutsfm", model_id = "stub",
                      index = "day", id = "store")
spec
#> zuk reg Model Specification (regression)
#> 
#> Main Arguments:
#>   context_length = 512
#> 
#> Engine-Specific Arguments:
#>   model_id = stub
#>   index = day
#>   id = store
#> 
#> Computational engine: zutsfm 
#> 
```
