"""Orthographic Robustness Score (ORS) & paired ΔF1 evaluation utilities.

Addresses the mathematical caveat noted in the research review:
  ORS = 1 - (F1_orig - F1_var) / F1_orig  ≡  F1_var / F1_orig
This ratio diverges when F1_orig -> 0 (rare classes!) and exceeds 1.0 when a
perturbation accidentally improves F1. Therefore we always report:
  1. Paired absolute ΔF1 = F1_orig - F1_var with sentence-level bootstrap 95% CI
  2. ORS ONLY when F1_orig >= min_baseline_f1 (default 0.10), plus explicit
     `exceeds_one` and `degenerate_baseline` flags.
"""

from __future__ import annotations

from typing import Any

from evaluation.significance.stats import paired_bootstrap_ci
from evaluation.span_metrics.scorers import evaluate_strict_spans


def compute_safe_ors(
    f1_orig: float,
    f1_var: float,
    min_baseline_f1: float = 0.10,
) -> dict[str, Any]:
    delta = f1_orig - f1_var
    if f1_orig < min_baseline_f1:
        return {
            "f1_orig": f1_orig,
            "f1_variant": f1_var,
            "delta_f1": delta,
            "ors": None,
            "degenerate_baseline": True,
            "exceeds_one": False,
        }
    ors = 1.0 - (delta / f1_orig)
    return {
        "f1_orig": f1_orig,
        "f1_variant": f1_var,
        "delta_f1": delta,
        "ors": float(ors),
        "degenerate_baseline": False,
        "exceeds_one": bool(ors > 1.0 + 1e-12),
    }


def evaluate_perturbation(
    y_true_orig: list[list[str]],
    pred_orig: list[list[str]],
    y_true_var: list[list[str]],
    pred_var: list[list[str]],
    min_baseline_f1: float = 0.10,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    s_orig = evaluate_strict_spans(y_true_orig, pred_orig)
    s_var = evaluate_strict_spans(y_true_var, pred_var)
    overall = compute_safe_ors(s_orig["micro_f1"], s_var["micro_f1"], min_baseline_f1=min_baseline_f1)

    # Paired bootstrap CI requires equal sentence lists
    boot = None
    if len(y_true_orig) == len(y_true_var) and all(len(a) == len(b) for a, b in zip(y_true_orig, y_true_var)):
        boot = paired_bootstrap_ci(y_true_orig, pred_orig, pred_var, n_bootstrap=n_bootstrap, seed=seed)

    per_class: dict[str, Any] = {}
    for cls, stats in s_orig["per_class"].items():
        if stats["support"] == 0:
            continue
        f_var = s_var["per_class"].get(cls, {}).get("f1", 0.0)
        per_class[cls] = compute_safe_ors(stats["f1"], f_var, min_baseline_f1=min_baseline_f1)

    return {
        "overall": overall,
        "paired_bootstrap_orig_minus_var": boot,
        "boundary_f1_orig": s_orig["exact_boundary_f1"],
        "boundary_f1_var": s_var["exact_boundary_f1"],
        "delta_boundary_f1": s_orig["exact_boundary_f1"] - s_var["exact_boundary_f1"],
        "per_class": per_class,
    }
