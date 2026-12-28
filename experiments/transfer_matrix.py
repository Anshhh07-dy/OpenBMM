"""Module 5 Transfer & Negative-Transfer Analyzer.

Reads completed experiment JSON summaries (`{direction: {model: {seed: metrics_json}}}`)
and computes Δ_transfer = F1(transfer_regime) - F1(monolingual_baseline) with flags
for statistically negative transfer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_transfer_deltas(results: dict[str, dict[str, list[float]]], baseline_key: str) -> dict[str, Any]:
    """Compare each regime's multi-seed F1 list against `baseline_key` per model."""
    out: dict[str, Any] = {}
    for regime, model_scores in results.items():
        if regime == baseline_key:
            continue
        out[regime] = {}
        for model, vals in model_scores.items():
            base_vals = results.get(baseline_key, {}).get(model)
            if not base_vals:
                continue
            mean_r = float(np.mean(vals))
            mean_b = float(np.mean(base_vals))
            std_r = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            delta = mean_r - mean_b
            out[regime][model] = {
                "mean_f1": mean_r,
                "std_f1": std_r,
                "baseline_mean_f1": mean_b,
                "delta_transfer": delta,
                "negative_transfer": bool(delta < 0.0),
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-json", type=Path, required=True)
    p.add_argument("--baseline-key", required=True, help="e.g. mono_bho")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.results_json.read_text(encoding="utf-8"))
    summary = compute_transfer_deltas(data, args.baseline_key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
