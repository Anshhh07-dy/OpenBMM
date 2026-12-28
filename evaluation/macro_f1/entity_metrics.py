"""Entity-centric Macro-F1 metrics with rare-class support segregation."""

from __future__ import annotations

from typing import Any


def compute_entity_macro_report(
    per_class: dict[str, dict[str, Any]],
    min_support_threshold: int = 20,
) -> dict[str, Any]:
    """Compute unweighted entity-only Macro P/R/F1 across all gold classes and N >= threshold."""
    gold_classes = {k: v for k, v in per_class.items() if v["support"] > 0}
    if not gold_classes:
        return {
            "macro_precision_all": 0.0,
            "macro_recall_all": 0.0,
            "macro_f1_all": 0.0,
            "num_gold_classes": 0,
            "macro_f1_supported": 0.0,
            "num_supported_classes": 0,
            "min_support_threshold": min_support_threshold,
            "zero_f1_classes": [],
            "ultra_rare_classes": [],
            "pr_skew_p_minus_r": 0.0,
        }

    n_all = len(gold_classes)
    mp = sum(v["precision"] for v in gold_classes.values()) / n_all
    mr = sum(v["recall"] for v in gold_classes.values()) / n_all
    mf1 = sum(v["f1"] for v in gold_classes.values()) / n_all

    supported = {k: v for k, v in gold_classes.items() if v["support"] >= min_support_threshold}
    ultra_rare = sorted(k for k, v in gold_classes.items() if v["support"] < min_support_threshold)
    zero_f1 = sorted(k for k, v in gold_classes.items() if v["f1"] == 0.0)
    sup_mf1 = sum(v["f1"] for v in supported.values()) / len(supported) if supported else 0.0

    return {
        "macro_precision_all": mp,
        "macro_recall_all": mr,
        "macro_f1_all": mf1,
        "num_gold_classes": n_all,
        "macro_f1_supported": sup_mf1,
        "num_supported_classes": len(supported),
        "min_support_threshold": min_support_threshold,
        "zero_f1_classes": zero_f1,
        "ultra_rare_classes": ultra_rare,
        "pr_skew_p_minus_r": mp - mr,
    }
