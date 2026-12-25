#!/usr/bin/env python3
"""Generate compact TimesFM 2.5 forecast fixtures from pinned official code.

Required environment variables:
  TIMESFM_SOURCE       checkout of google-research/timesfm at SOURCE_COMMIT
  TIMESFM_CHECKPOINT   directory containing model.safetensors, or that file

Usage:
  python .agents/generate-timesfm-reference.py tests/testthat/fixtures/timesfm
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE_COMMIT = "3dae50b20d7a724981e8ea36cda75578f80dd2dc"
CHECKPOINT_ID = "google/timesfm-2.5-200m-pytorch"
CHECKPOINT_REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def assert_source_pin(source: Path) -> None:
  actual = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=source, text=True
  ).strip()
  if actual != SOURCE_COMMIT:
    raise RuntimeError(f"TimesFM source is {actual}; expected {SOURCE_COMMIT}")


def generated_context(spec: dict) -> np.ndarray:
  kind = spec["kind"]
  length = int(spec["length"])
  x = np.arange(1, length + 1, dtype=np.float32)
  if kind == "trend_seasonal":
    return (100.0 + 0.15 * x + 4.0 * np.sin(x * 2.0 * np.pi / 12.0)).astype(
      np.float32
    )
  if kind == "long_trend_seasonal":
    return (50.0 + 0.002 * x + 2.0 * np.sin(x * 2.0 * np.pi / 24.0)).astype(
      np.float32
    )
  if kind == "mixed_sign":
    # Crosses zero repeatedly and ends below it. The official decoder only
    # clamps forecasts to be non-negative when every observed value is
    # non-negative, so a series like this is the one that exercises the other
    # branch --- and every other fixture here is strictly positive.
    return (3.0 * np.sin(x * 2.0 * np.pi / 16.0) - 0.05 * x).astype(np.float32)
  raise ValueError(f"Unknown context generator: {kind}")


def round_up(value: int, multiple: int) -> int:
  return ((value + multiple - 1) // multiple) * multiple


def fixture_cases() -> list[dict]:
  return [
    {
      "name": "typical",
      "contexts": [
        {"kind": "trend_seasonal", "length": 96},
      ],
      "horizon": 12,
      "max_context": 96,
    },
    {
      "name": "short_context",
      "contexts": [
        {"values": [3.0, 4.5, 4.0]},
      ],
      "horizon": 8,
      "max_context": 32,
    },
    {
      "name": "context_truncation",
      "contexts": [
        {"kind": "long_trend_seasonal", "length": 16270},
      ],
      "horizon": 4,
      # The official decoder rounds any positive horizon to a 128-value output
      # patch. 16,256 is therefore the largest context with context+horizon
      # still inside the 16,384 token limit.
      "max_context": 16256,
    },
    {
      "name": "mixed_sign",
      "contexts": [
        {"kind": "mixed_sign", "length": 96},
      ],
      "horizon": 12,
      "max_context": 96,
    },
    {
      "name": "batch_agreement",
      "contexts": [
        {"kind": "trend_seasonal", "length": 64},
        {"values": [20.0 + 0.25 * i for i in range(1, 49)]},
      ],
      "horizon": 6,
      "max_context": 64,
    },
    # The two below are the only fixtures past one 128-value output block, so
    # they are the ones that run the autoregressive decode through the
    # key-value cache. The longest horizon takes seven decode steps.
    #
    # They run the pinned code in float64. In float32 the reference's own
    # long-horizon output is 1.4 times the atol/rtol budget away from its
    # float64 output (2026-12-25), so float32 rounding, not the model, would
    # decide whether a port passes. The inputs are the same float32 values.
    {
      "name": "long_horizon",
      "contexts": [
        {"kind": "trend_seasonal", "length": 500},
      ],
      "horizon": 1024,
      "max_context": 512,
      "precision": "float64",
    },
    # Two series decoded together. Their padding stays inside the first
    # patch: a whole patch of padding gives the reference's attention a query
    # whose keys are all masked, and it returns NaN, so no fixture can pin
    # that case.
    {
      "name": "decode_batch",
      "contexts": [
        {"kind": "trend_seasonal", "length": 500},
        {"kind": "mixed_sign", "length": 490},
      ],
      "horizon": 300,
      "max_context": 512,
      "precision": "float64",
    },
  ]


def materialize_context(spec: dict) -> np.ndarray:
  if "values" in spec:
    return np.asarray(spec["values"], dtype=np.float32)
  return generated_context(spec)


@contextlib.contextmanager
def reference_precision(model, precision: str):
  """Runs the pinned model in `precision` for the cases that ask for float64.

  The compiled decode casts its inputs with `.to(torch.float32)`, and the
  decode allocates its statistics and cache in the default dtype, so both
  point at float64 while it runs. Casting the float32 weights up and back is
  exact.
  """
  import torch  # pylint: disable=import-outside-toplevel

  if precision == "float32":
    yield
    return
  if precision != "float64":
    raise ValueError(f"Unknown precision: {precision}")
  single = torch.float32
  default = torch.get_default_dtype()
  model.model.double()
  torch.set_default_dtype(torch.float64)
  torch.float32 = torch.float64
  try:
    yield
  finally:
    torch.float32 = single
    torch.set_default_dtype(default)
    model.model.float()


def batch_loop_difference(model, configs, forecast_config, case, contexts, point, full):
  """Evaluates each context separately; the largest batch/loop difference."""
  model.compile(
    configs.ForecastConfig(
      **{
        **forecast_config.__dict__,
        "per_core_batch_size": 1,
      }
    )
  )
  loop_point = []
  loop_full = []
  for context in contexts:
    each_point, each_full = model.forecast(case["horizon"], [context])
    loop_point.append(each_point[0])
    loop_full.append(each_full[0])
  loop_point = np.asarray(loop_point)
  loop_full = np.asarray(loop_full)
  max_difference = max(
    float(np.max(np.abs(point - loop_point))),
    float(np.max(np.abs(full - loop_full))),
  )
  if max_difference > 1e-4:
    raise RuntimeError(f"batch/loop reference mismatch: {max_difference}")
  return max_difference


def main() -> None:
  if len(sys.argv) != 2:
    raise SystemExit("usage: generate-timesfm-reference.py OUTPUT_DIR")
  source = Path(os.environ["TIMESFM_SOURCE"]).resolve()
  checkpoint = Path(os.environ["TIMESFM_CHECKPOINT"]).resolve()
  output_dir = Path(sys.argv[1]).resolve()
  assert_source_pin(source)
  sys.path.insert(0, str(source / "src"))

  from timesfm import configs  # pylint: disable=import-error,import-outside-toplevel
  from timesfm.timesfm_2p5.timesfm_2p5_torch import (  # pylint: disable=import-error,import-outside-toplevel
    TimesFM_2p5_200M_torch,
  )

  model = TimesFM_2p5_200M_torch(torch_compile=False)
  model.load_checkpoint(str(checkpoint), torch_compile=False)
  output_dir.mkdir(parents=True, exist_ok=True)

  for case in fixture_cases():
    contexts = [materialize_context(spec) for spec in case["contexts"]]
    context_files = []
    for index, context in enumerate(contexts, start=1):
      context_file = f"{case['name']}-context-{index}.f32"
      np.asarray(context, dtype="<f4").tofile(output_dir / context_file)
      context_files.append(context_file)
    forecast_config = configs.ForecastConfig(
        max_context=case["max_context"],
        max_horizon=round_up(case["horizon"], 128),
        per_core_batch_size=len(contexts),
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
      )
    precision = case.get("precision", "float32")
    with reference_precision(model, precision):
      model.compile(forecast_config)
      point, full = model.forecast(case["horizon"], list(contexts))
      loop_difference = None
      if case["name"] in ("batch_agreement", "decode_batch"):
        loop_difference = batch_loop_difference(
          model, configs, forecast_config, case, contexts, point, full
        )
    payload = {
      "schema_version": 1,
      "name": case["name"],
      "source_commit": SOURCE_COMMIT,
      "model_id": CHECKPOINT_ID,
      "revision": CHECKPOINT_REVISION,
      "reference": {
        "numpy": np.__version__,
        "torch": __import__("torch").__version__,
        "use_continuous_quantile_head": True,
        "force_flip_invariance": True,
        "infer_is_positive": True,
        "fix_quantile_crossing": True,
      },
      "context_specs": case["contexts"],
      "context_files": context_files,
      "max_context": case["max_context"],
      "horizon": case["horizon"],
      "quantile_levels": QUANTILE_LEVELS,
      "expected_point": point.tolist(),
      # Channel zero is the mean and channels 1:10 are the trained quantiles.
      "expected_quantiles": full[..., 1:].tolist(),
      # Compared as |actual - expected| <= atol + rtol * |expected|, the
      # criterion torch.testing.assert_close() and the upstream TimesFM tests
      # use. A single absolute number is the wrong shape here: these forecasts
      # sit near 116, where 1e-4 absolute is 8.6e-7 relative --- tighter than
      # PyTorch's own float32 default --- while the same number would be very
      # loose on a series near zero.
      "atol": 1e-4,
      "rtol": 1e-5,
    }
    if precision != "float32":
      payload["reference"]["precision"] = precision
    if loop_difference is not None:
      payload["batch_loop_max_abs_difference"] = loop_difference
    path = output_dir / f"{case['name']}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
  main()
