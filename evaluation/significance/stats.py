"""Multi-seed aggregation, paired bootstrap confidence intervals, and approximate randomization."""

from __future__ import annotations

import numpy as np

from evaluation.span_metrics.scorers import evaluate_strict_spans


def summarize_seeds(scores: list[float]) -> dict[str, float]:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty scores list")
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n_seeds": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _sentence_span_counts(
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sentence (tp, pred, gold) arrays for O(1) bootstrap/randomization."""
    from datasets.annotations.format_converters import bio_to_spans

    n = len(y_true)
    tps = np.zeros(n, dtype=np.int64)
    prs = np.zeros(n, dtype=np.int64)
    gts = np.zeros(n, dtype=np.int64)
    for i, (gt, pr) in enumerate(zip(y_true, y_pred)):
        gs = {(s["start"], s["end"], s["label"]) for s in bio_to_spans(gt)}
        ps = {(s["start"], s["end"], s["label"]) for s in bio_to_spans(pr)}
        tps[i] = len(gs & ps)
        prs[i] = len(ps)
        gts[i] = len(gs)
    return tps, prs, gts


def _f1_from_counts(tp: float, pr: float, gt: float) -> float:
    denom = pr + gt
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def paired_bootstrap_ci(
    y_true: list[list[str]],
    pred_a: list[list[str]],
    pred_b: list[list[str]],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for strict span micro-F1 difference (F1_A - F1_B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty evaluation set")

    tp_a, pr_a, gt_a = _sentence_span_counts(y_true, pred_a)
    tp_b, pr_b, gt_b = _sentence_span_counts(y_true, pred_b)

    f1_a = _f1_from_counts(tp_a.sum(), pr_a.sum(), gt_a.sum())
    f1_b = _f1_from_counts(tp_b.sum(), pr_b.sum(), gt_b.sum())
    obs_diff = f1_a - f1_b

    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        fa = _f1_from_counts(tp_a[idx].sum(), pr_a[idx].sum(), gt_a[idx].sum())
        fb = _f1_from_counts(tp_b[idx].sum(), pr_b[idx].sum(), gt_b[idx].sum())
        diffs[b] = fa - fb

    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    # Two-sided bootstrap p-value centered at 0
    p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "f1_a": f1_a,
        "f1_b": f1_b,
        "diff_a_minus_b": obs_diff,
        "ci_low": lo,
        "ci_high": hi,
        "alpha": alpha,
        "p_value_bootstrap": min(1.0, p_val),
    }


def approximate_randomization_test(
    y_true: list[list[str]],
    pred_a: list[list[str]],
    pred_b: list[list[str]],
    n_iters: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided sentence-level approximate randomization test (Yeh 2000)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    tp_a, pr_a, gt_a = _sentence_span_counts(y_true, pred_a)
    tp_b, pr_b, gt_b = _sentence_span_counts(y_true, pred_b)
    obs = abs(_f1_from_counts(tp_a.sum(), pr_a.sum(), gt_a.sum()) - _f1_from_counts(tp_b.sum(), pr_b.sum(), gt_b.sum()))

    gt_sum = float(gt_a.sum())
    extreme = 0
    for _ in range(n_iters):
        swap = rng.random(n) < 0.5
        tpa = float(np.where(swap, tp_b, tp_a).sum())
        pra = float(np.where(swap, pr_b, pr_a).sum())
        tpb = float(np.where(swap, tp_a, tp_b).sum())
        prb = float(np.where(swap, pr_a, pr_b).sum())
        diff = abs(_f1_from_counts(tpa, pra, gt_sum) - _f1_from_counts(tpb, prb, gt_sum))
        if diff >= obs - 1e-12:
            extreme += 1

    return {
        "abs_diff": obs,
        "p_value": float((extreme + 1) / (n_iters + 1)),
        "n_iters": n_iters,
    }


def bootstrap_single_model_ci(
    y_true: list[list[str]],
    y_pred: list[list[str]],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap CI for a single system's strict span micro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    tp, pr, gt = _sentence_span_counts(y_true, y_pred)
    obs = evaluate_strict_spans(y_true, y_pred)["micro_f1"]
    vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        vals[b] = _f1_from_counts(tp[idx].sum(), pr[idx].sum(), gt[idx].sum())
    return {
        "micro_f1": obs,
        "ci_low": float(np.quantile(vals, alpha / 2.0)),
        "ci_high": float(np.quantile(vals, 1.0 - alpha / 2.0)),
        "alpha": alpha,
    }
