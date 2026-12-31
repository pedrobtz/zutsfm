# zutsfm: Native Time-Series Foundation Models

Runs open time-series foundation models natively in 'R'. It provides a
pretrained-checkpoint loader backed by a curated catalogue and an
architecture constructor registry, a versioned execution contract and
conformance harness, explicit capability metadata, batched panel
inference on the CPU through the 'zulm' tensor runtime, and a standard
forecast object backed by 'distributional'. The supported architectures
are 'TimesFM' 2.5, 'Toto' 2.0 and 'Chronos-2', each loaded from an
immutable checkpoint and verified against pinned reference outputs; see
Das et al. (2024)
[doi:10.48550/arXiv.2310.10688](https://doi.org/10.48550/arXiv.2310.10688)
, Khwaja et al. (2026)
[doi:10.48550/arXiv.2605.20119](https://doi.org/10.48550/arXiv.2605.20119)
and Ansari et al. (2025)
[doi:10.48550/arXiv.2510.15821](https://doi.org/10.48550/arXiv.2510.15821)
. 'Chronos-2' also takes multivariate targets and past and known-future
covariates. The engine is framework-neutral, with optional adapters for
'tidymodels' (via 'parsnip' and 'dials') and the 'tidyverts' ecosystem
(via 'fabletools').

## See also

Useful links:

- <https://pedrobtz.github.io/zutsfm/>

- <https://github.com/pedrobtz/zutsfm>

- Report bugs at <https://github.com/pedrobtz/zutsfm/issues>

## Author

**Maintainer**: Pedro Botz <pedrobtz@gmail.com> \[copyright holder\]

Authors:

- Pedro Botz <pedrobtz@gmail.com> \[copyright holder\]

Other contributors:

- Google LLC (TimesFM reference implementation) \[copyright holder,
  contributor\]

- Datadog Inc. (Toto 2.0 reference implementation) \[copyright holder,
  contributor\]

- Amazon.com Inc. (Chronos-2 reference implementation) \[copyright
  holder, contributor\]
