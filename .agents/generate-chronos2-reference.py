#!/usr/bin/env python3
"""Generate compact Chronos-2 forecast fixtures from pinned official code.

Required environment variables:
  CHRONOS_SOURCE       checkout of amazon-science/chronos-forecasting at SOURCE_COMMIT
  CHRONOS_CHECKPOINT   the Hub snapshot of the chosen checkpoint at its pinned
                       revision: a directory containing config.json and
                       model.safetensors

Usage:
  python .agents/generate-chronos2-reference.py tests/testthat/fixtures/chronos2
  python .agents/generate-chronos2-reference.py \
    tests/testthat/fixtures/chronos2/small autogluon/chronos-2-small
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCE_COMMIT = "8589d1988e9676817548e9626738ff06b6ca6370"
# Every checkpoint this generator certifies, by Hub id, at its immutable
# revision. The two share one architecture and differ only in width, depth and
# the trained quantile grid, which is read from the checkpoint itself.
CHECKPOINTS = {
  "amazon/chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
  "autogluon/chronos-2-small": "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
}
DEFAULT_CHECKPOINT = "amazon/chronos-2"
OUTPUT_PATCH_SIZE = 16


def assert_checkpoint_pin(checkpoint: Path, revision: str) -> None:
  # A Hub snapshot directory is named for its revision. Refuse one at any
  # other revision; a directory not named like a commit cannot be checked.
  name = checkpoint.name
  if len(name) == 40 and all(c in "0123456789abcdef" for c in name) and name != revision:
    raise RuntimeError(f"Checkpoint snapshot is {name}; expected {revision}")


def assert_source_pin(source: Path) -> None:
  actual = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=source, text=True
  ).strip()
  if actual != SOURCE_COMMIT:
    raise RuntimeError(f"Chronos source is {actual}; expected {SOURCE_COMMIT}")


def series(kind: str, length: int, rng: np.random.Generator) -> np.ndarray:
  x = np.arange(1, length + 1, dtype=np.float32)
  if kind == "trend_seasonal":
    return (100.0 + 0.5 * x + 10.0 * np.sin(x * 2.0 * np.pi / 24.0)).astype(np.float32)
  if kind == "mixed_sign":
    # Crosses zero and ends below it, so the negative branch of the sinh
    # inverse has a reference attached; every other case here is positive.
    return (3.0 * np.sin(x * 2.0 * np.pi / 16.0) - 0.05 * x).astype(np.float32)
  if kind == "flat":
    # Zero variance reaches the instance-norm epsilon clamp, which a smooth
    # series never does.
    return np.full(length, 7.5, dtype=np.float32)
  if kind == "promo_driver":
    return (x % 12 < 3).astype(np.float32)
  if kind == "promo_target":
    driver = (x % 12 < 3).astype(np.float32)
    return (100.0 + 0.4 * x + 25.0 * driver + rng.normal(0, 1.5, length)).astype(np.float32)
  if kind == "co_seasonal":
    # Shares the daily cycle of `trend_seasonal` at another level and slope,
    # so a second target in the same task has something to tell the first.
    return (50.0 + 0.2 * x + 8.0 * np.sin(x * 2.0 * np.pi / 24.0)
            + rng.normal(0, 0.5, length)).astype(np.float32)
  if kind == "lagged_driver":
    # Observed only in the past: a pulse train whose effect on the target
    # arrives six steps later.
    return ((x % 20) < 4).astype(np.float32)
  if kind == "lagged_target":
    driver = (((x - 6) % 20) < 4).astype(np.float32)
    return (80.0 + 0.3 * x + 30.0 * driver + rng.normal(0, 1.0, length)).astype(np.float32)
  if kind == "load_like":
    # A long hourly-style series: a daily and a weekly cycle on a level, the
    # shape the consumer forecasts from up to 8192 points of history.
    return (6000.0 + 900.0 * np.sin(x * 2.0 * np.pi / 24.0)
            + 400.0 * np.sin(x * 2.0 * np.pi / 168.0)
            + rng.normal(0, 60.0, length)).astype(np.float32)
  raise ValueError(f"Unknown series generator: {kind}")


def fixture_cases() -> list[dict]:
  # Chronos-2 accepts any context length -- it pads internally -- so unlike the
  # Toto fixtures these need not be patch-aligned.
  return [
    {"name": "typical", "rows": [{"kind": "trend_seasonal", "length": 256}],
     "horizon": 24},
    {"name": "short_context", "rows": [{"kind": "trend_seasonal", "length": 48}],
     "horizon": 8},
    {"name": "long_horizon", "rows": [{"kind": "trend_seasonal", "length": 512}],
     "horizon": 96},
    {"name": "mixed_sign", "rows": [{"kind": "mixed_sign", "length": 128}],
     "horizon": 16},
    {"name": "flat_context", "rows": [{"kind": "flat", "length": 96}],
     "horizon": 8},
    # Two independent series in one call: `group_ids` keeps them apart, so each
    # must match what it would produce alone.
    {"name": "independent_batch",
     "rows": [{"kind": "trend_seasonal", "length": 192},
              {"kind": "mixed_sign", "length": 192}],
     "horizon": 12, "groups": [0, 1]},
    # One task: a target plus a covariate whose future is known. This is the
    # case no contract-1.0 architecture can express.
    {"name": "future_covariate",
     "rows": [{"kind": "promo_target", "length": 192},
              {"kind": "promo_driver", "length": 192}],
     "horizon": 16, "groups": [0, 0], "targets": [True, False],
     "future": [None, "promo_driver_future"]},
    # One task of two targets: both rows are forecast, and each may attend to
    # the other. Unequal lengths, so the shorter row's leading patch is
    # unobserved padding inside the group.
    {"name": "multivariate",
     "rows": [{"kind": "trend_seasonal", "length": 192},
              {"kind": "co_seasonal", "length": 176}],
     "horizon": 24, "groups": [0, 0], "targets": [True, True]},
    # One task of a target plus a covariate observed only in the past: no
    # future values for either row, and only the target is forecast.
    {"name": "past_covariate",
     "rows": [{"kind": "lagged_target", "length": 200},
              {"kind": "lagged_driver", "length": 200}],
     "horizon": 16, "groups": [0, 0], "targets": [True, False]},
    # The consumer's regime: the full 8192-point context and a three-day
    # hourly horizon, which needs five output patches.
    {"name": "long_context", "rows": [{"kind": "load_like", "length": 8192}],
     "horizon": 72},
    # Longer than the checkpoint's context, so the reference truncates to the
    # most recent 8192 points; the port must keep the same ones.
    {"name": "context_truncation", "rows": [{"kind": "load_like", "length": 8300}],
     "horizon": 24},
  ]


def main() -> None:
  if len(sys.argv) not in (2, 3):
    raise SystemExit("usage: generate-chronos2-reference.py OUTPUT_DIR [CHECKPOINT_ID]")
  checkpoint_id = sys.argv[2] if len(sys.argv) == 3 else DEFAULT_CHECKPOINT
  if checkpoint_id not in CHECKPOINTS:
    raise SystemExit(f"unknown checkpoint {checkpoint_id}; expected one of {sorted(CHECKPOINTS)}")
  revision = CHECKPOINTS[checkpoint_id]
  source = Path(os.environ["CHRONOS_SOURCE"]).resolve()
  # Not resolved: a Hub snapshot's files are symlinks into the blob store,
  # and the snapshot directory's own name is the revision being checked.
  checkpoint = Path(os.path.abspath(os.environ["CHRONOS_CHECKPOINT"]))
  output_dir = Path(sys.argv[1]).resolve()
  assert_source_pin(source)
  assert_checkpoint_pin(checkpoint, revision)
  sys.path.insert(0, str(source / "src"))

  import torch  # pylint: disable=import-outside-toplevel
  from chronos.chronos2.model import Chronos2Model  # pylint: disable=import-error,import-outside-toplevel

  model = Chronos2Model.from_pretrained(str(checkpoint)).eval()
  quantile_levels = [float(q) for q in model.chronos_config.quantiles]
  output_dir.mkdir(parents=True, exist_ok=True)

  for case in fixture_cases():
    rng = np.random.default_rng(20260905)
    rows = [series(spec["kind"], spec["length"], rng) for spec in case["rows"]]
    width = max(len(row) for row in rows)
    padded = np.full((len(rows), width), np.nan, dtype=np.float32)
    for index, row in enumerate(rows):
      padded[index, width - len(row):] = row

    horizon = case["horizon"]
    num_output_patches = int(np.ceil(horizon / OUTPUT_PATCH_SIZE))
    targets = case.get("targets", [True] * len(rows))
    group_ids = case.get("groups", list(range(len(rows))))

    future = None
    future_values: list[list[float]] = []
    if "future" in case:
      future = np.full((len(rows), horizon), np.nan, dtype=np.float32)
      for index, spec in enumerate(case["future"]):
        if spec is None:
          future_values.append([])
          continue
        ahead = (np.arange(len(rows[index]) + 1, len(rows[index]) + horizon + 1) % 12 < 3)
        future[index] = ahead.astype(np.float32)
        future_values.append(future[index].tolist())
    else:
      future_values = [[] for _ in rows]

    with torch.no_grad():
      out = model(
        context=torch.tensor(padded),
        group_ids=torch.tensor(group_ids, dtype=torch.long),
        future_covariates=None if future is None else torch.tensor(future),
        num_output_patches=num_output_patches,
      )
    quantiles = out.quantile_preds[:, :, :horizon].numpy()   # (rows, q, h)

    context_files = []
    for index, row in enumerate(rows, start=1):
      context_file = f"{case['name']}-context-{index}.f32"
      np.asarray(row, dtype="<f4").tofile(output_dir / context_file)
      context_files.append(context_file)

    payload = {
      "schema_version": 1,
      "name": case["name"],
      "source_commit": SOURCE_COMMIT,
      "model_id": checkpoint_id,
      "revision": revision,
      "reference": {"numpy": np.__version__, "torch": torch.__version__},
      "context_specs": case["rows"],
      "context_files": context_files,
      "horizon": horizon,
      "group_ids": [str(g) for g in group_ids],
      "targets": targets,
      "future": future_values,
      "quantile_levels": quantile_levels,
      # One entry per *target* row, matching what the engine returns.
      "expected_quantiles": [
        quantiles[index].T.tolist()
        for index, is_target in enumerate(targets) if is_target
      ],
      "atol": 1e-4,
      "rtol": 1e-5,
    }
    (output_dir / f"{case['name']}.json").write_text(json.dumps(payload))
    print(f"wrote {case['name']}: {sum(targets)} target(s) x {horizon}")


if __name__ == "__main__":
  main()
