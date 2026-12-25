# `zutsfm` design

Every model runs on the zulm tensor runtime, CPU only.

This file is an index. zutsfm predates the portfolio's single
`.agents/design.md`, and its design lives in the documents below. Edit
them, not this file.

- [`plan.md`](plan.md): the mission, design principles, the public contract
  (discovery, lifecycle, the execution contract and the forecast and adapter
  surfaces), how the engine is organised, the model strategy, the
  verification strategy and the non-goals for 0.1.0.
- [`consumer-api.md`](consumer-api.md): the release requirements R1 to R5
  that downstream packages such as `tsai` rely on, including the
  catalogue's columns and the classed error hierarchy.
- [`contract-v2.md`](contract-v2.md): the grouped-target and covariate input
  contract that Chronos-2 needs.
- [`roadmap.md`](roadmap.md): the stages to 0.1.0, their exit criteria, the
  architectural decisions and what comes after.

The feasibility notes (`timesfm-feasibility.md`, `toto-feasibility.md`,
`chronos2-feasibility.md`) record each port's upstream analysis. The wider
context, shared with other packages, is
[RFC 0002](https://github.com/pedrobtz/packages/blob/main/rfcs/started/0002-time-series-foundation-models.md).
