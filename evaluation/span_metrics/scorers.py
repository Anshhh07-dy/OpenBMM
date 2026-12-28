"""Strict entity-span metrics, nervaluate-style error taxonomy, and legacy comparison metrics.

Exposes:
- `evaluate_strict_spans`: exact (start, end, label) micro P/R/F1, exact boundary accuracy
  (label-agnostic), illegal BIO count, and SemEval/nervaluate breakdown
  (correct, incorrect_type, partial, missed, spurious).
- `evaluate_legacy_token_metrics`: token-level support-weighted F1 (with and without `O`)
  plus trivial all-`O` dummy baseline (for reproducing Mundotiya et al. headline inflation).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sklearn.metrics import precision_recall_fscore_support

from datasets.annotations.format_converters import bio_to_spans
from evaluation.span_metrics.bio_constraints import find_illegal_bio_transitions


def _safe_prf(tp: int, pred_total: int, gold_total: int) -> tuple[float, float, float]:
    p = tp / pred_total if pred_total > 0 else 0.0
    r = tp / gold_total if gold_total > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_strict_spans(
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> dict[str, Any]:
    """Compute strict entity-span metrics and nervaluate-style error decomposition."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Sentence count mismatch: {len(y_true)} vs {len(y_pred)}")

    strict_tp = 0
    exact_boundary_tp = 0
    gold_total = 0
    pred_total = 0

    correct = 0
    incorrect_type = 0
    partial = 0
    missed = 0
    spurious = 0

    per_class_tp: Counter[str] = Counter()
    per_class_gold: Counter[str] = Counter()
    per_class_pred: Counter[str] = Counter()

    for gt_seq, pr_seq in zip(y_true, y_pred):
        if len(gt_seq) != len(pr_seq):
            raise ValueError(f"Token length mismatch: {len(gt_seq)} vs {len(pr_seq)}")
        gt_spans = bio_to_spans(gt_seq)
        pr_spans = bio_to_spans(pr_seq)

        gt_set = {(s["start"], s["end"], s["label"]) for s in gt_spans}
        pr_set = {(s["start"], s["end"], s["label"]) for s in pr_spans}
        strict_tp += len(gt_set & pr_set)

        gt_bounds = {(s["start"], s["end"]) for s in gt_spans}
        pr_bounds = {(s["start"], s["end"]) for s in pr_spans}
        exact_boundary_tp += len(gt_bounds & pr_bounds)

        gold_total += len(gt_spans)
        pred_total += len(pr_spans)

        for s in gt_spans:
            per_class_gold[s["label"]] += 1
        for s in pr_spans:
            per_class_pred[s["label"]] += 1
        for _, _, lbl in (gt_set & pr_set):
            per_class_tp[lbl] += 1

        # Exclusive SemEval/nervaluate alignment per sentence
        matched_gt: set[int] = set()
        matched_pr: set[int] = set()

        for gi, gs in enumerate(gt_spans):
            for pi, ps in enumerate(pr_spans):
                if pi in matched_pr:
                    continue
                if gs["start"] == ps["start"] and gs["end"] == ps["end"]:
                    matched_gt.add(gi)
                    matched_pr.add(pi)
                    if gs["label"] == ps["label"]:
                        correct += 1
                    else:
                        incorrect_type += 1
                    break

        for gi, gs in enumerate(gt_spans):
            if gi in matched_gt:
                continue
            for pi, ps in enumerate(pr_spans):
                if pi in matched_pr:
                    continue
                if max(gs["start"], ps["start"]) < min(gs["end"], ps["end"]):
                    matched_gt.add(gi)
                    matched_pr.add(pi)
                    partial += 1
                    break

        missed += len(gt_spans) - len(matched_gt)
        spurious += len(pr_spans) - len(matched_pr)

    micro_p, micro_r, micro_f1 = _safe_prf(strict_tp, pred_total, gold_total)
    bound_p, bound_r, bound_f1 = _safe_prf(exact_boundary_tp, pred_total, gold_total)

    all_labels = sorted(set(per_class_gold.keys()) | set(per_class_pred.keys()))
    per_class: dict[str, dict[str, Any]] = {}
    for lbl in all_labels:
        p, r, f1 = _safe_prf(per_class_tp[lbl], per_class_pred[lbl], per_class_gold[lbl])
        per_class[lbl] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": per_class_gold[lbl],
            "predicted": per_class_pred[lbl],
            "tp": per_class_tp[lbl],
        }

    illegal = find_illegal_bio_transitions(y_pred)
    return {
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "exact_boundary_precision": bound_p,
        "exact_boundary_recall": bound_r,
        "exact_boundary_f1": bound_f1,
        "gold_spans": gold_total,
        "pred_spans": pred_total,
        "strict_tp": strict_tp,
        "illegal_bio_transitions": len(illegal),
        "error_taxonomy": {
            "correct": correct,
            "incorrect_type": incorrect_type,
            "partial": partial,
            "missed": missed,
            "spurious": spurious,
        },
        "per_class": per_class,
    }


def evaluate_legacy_token_metrics(
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> dict[str, float]:
    """Reproduce token-level support-weighted F1 (with & without `O`) and all-`O` dummy."""
    flat_true = [t for seq in y_true for t in seq]
    flat_pred = [t for seq in y_pred for t in seq]
    flat_dummy = ["O"] * len(flat_true)

    labels_all = sorted(set(flat_true) | set(flat_pred))
    labels_non_o = [l for l in labels_all if l != "O"]

    p_all, r_all, f1_all, _ = precision_recall_fscore_support(
        flat_true, flat_pred, labels=labels_all, average="weighted", zero_division=0
    )
    if labels_non_o:
        p_no, r_no, f1_no, _ = precision_recall_fscore_support(
            flat_true, flat_pred, labels=labels_non_o, average="weighted", zero_division=0
        )
    else:
        p_no = r_no = f1_no = 0.0

    _, _, dummy_f1_all, _ = precision_recall_fscore_support(
        flat_true, flat_dummy, labels=labels_all, average="weighted", zero_division=0
    )
    o_share = (sum(1 for t in flat_true if t == "O") / len(flat_true)) if flat_true else 0.0

    return {
        "o_token_share": float(o_share),
        "weighted_p_incl_o": float(p_all),
        "weighted_r_incl_o": float(r_all),
        "weighted_f1_incl_o": float(f1_all),
        "weighted_p_non_o": float(p_no),
        "weighted_r_non_o": float(r_no),
        "weighted_f1_non_o": float(f1_no),
        "all_o_dummy_weighted_f1_incl_o": float(dummy_f1_all),
        "headroom_over_dummy_f1": float(f1_all - dummy_f1_all),
    }


def evaluate_all(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, Any]:
    """Unified strict-span + legacy-token diagnostic report."""
    from evaluation.macro_f1.entity_metrics import compute_entity_macro_report

    strict = evaluate_strict_spans(y_true, y_pred)
    macro = compute_entity_macro_report(strict["per_class"])
    legacy = evaluate_legacy_token_metrics(y_true, y_pred)
    return {
        "strict_span": strict,
        "entity_macro": macro,
        "legacy_token": legacy,
    }
