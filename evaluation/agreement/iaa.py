"""Inter-Annotator Agreement (IAA) suite following Naamapadam & strict span standards.

Computes:
1. All-token Cohen's Kappa (BIO tag level)
2. Entity-only Cohen's Kappa (positions where at least one annotator assigned non-`O`)
3. Strict entity-span pairwise F1 (exact (start, end, label))
4. Categorized disagreement list ready for adjudication logs
"""

from __future__ import annotations

from typing import Any

from sklearn.metrics import cohen_kappa_score

from datasets.annotations.format_converters import bio_to_spans


def compute_iaa(
    annotator_a: list[list[str]],
    annotator_b: list[list[str]],
    sent_ids: list[str] | None = None,
) -> dict[str, Any]:
    if len(annotator_a) != len(annotator_b):
        raise ValueError("Sentence counts differ between annotators")

    flat_a: list[str] = []
    flat_b: list[str] = []
    ent_a: list[str] = []
    ent_b: list[str] = []

    span_matches = 0
    total_a = 0
    total_b = 0
    disagreements: list[dict[str, Any]] = []

    for idx, (seq_a, seq_b) in enumerate(zip(annotator_a, annotator_b)):
        if len(seq_a) != len(seq_b):
            raise ValueError(f"Token length mismatch at sentence {idx}")
        sid = sent_ids[idx] if sent_ids is not None else f"sent_{idx:05d}"

        for ta, tb in zip(seq_a, seq_b):
            flat_a.append(ta)
            flat_b.append(tb)
            if ta != "O" or tb != "O":
                ent_a.append(ta)
                ent_b.append(tb)

        sp_a = bio_to_spans(seq_a)
        sp_b = bio_to_spans(seq_b)
        set_a = {(s["start"], s["end"], s["label"]) for s in sp_a}
        set_b = {(s["start"], s["end"], s["label"]) for s in sp_b}
        span_matches += len(set_a & set_b)
        total_a += len(set_a)
        total_b += len(set_b)

        # Categorize span disagreements
        bounds_a = {(s["start"], s["end"]): s["label"] for s in sp_a}
        bounds_b = {(s["start"], s["end"]): s["label"] for s in sp_b}
        used_a: set[tuple[int, int]] = set()
        used_b: set[tuple[int, int]] = set()

        for b_key, lbl_a in bounds_a.items():
            if b_key in bounds_b:
                used_a.add(b_key)
                used_b.add(b_key)
                if lbl_a != bounds_b[b_key]:
                    disagreements.append({
                        "sent_id": sid,
                        "type": "LABEL_MISMATCH",
                        "span_a": list(b_key),
                        "label_a": lbl_a,
                        "span_b": list(b_key),
                        "label_b": bounds_b[b_key],
                    })

        for ba, la in bounds_a.items():
            if ba in used_a:
                continue
            overlap = None
            for bb, lb in bounds_b.items():
                if bb in used_b:
                    continue
                if max(ba[0], bb[0]) < min(ba[1], bb[1]):
                    overlap = (bb, lb)
                    break
            if overlap is not None:
                bb, lb = overlap
                used_a.add(ba)
                used_b.add(bb)
                disagreements.append({
                    "sent_id": sid,
                    "type": "BOUNDARY_MISMATCH",
                    "span_a": list(ba),
                    "label_a": la,
                    "span_b": list(bb),
                    "label_b": lb,
                })
            else:
                disagreements.append({
                    "sent_id": sid,
                    "type": "A_ONLY",
                    "span_a": list(ba),
                    "label_a": la,
                    "span_b": None,
                    "label_b": None,
                })

        for bb, lb in bounds_b.items():
            if bb not in used_b:
                disagreements.append({
                    "sent_id": sid,
                    "type": "B_ONLY",
                    "span_a": None,
                    "label_a": None,
                    "span_b": list(bb),
                    "label_b": lb,
                })

    kappa_all = float(cohen_kappa_score(flat_a, flat_b)) if len(set(flat_a) | set(flat_b)) > 1 else 1.0
    kappa_ent = float(cohen_kappa_score(ent_a, ent_b)) if ent_a and len(set(ent_a) | set(ent_b)) > 1 else (1.0 if ent_a == ent_b else 0.0)
    span_f1 = (2.0 * span_matches / (total_a + total_b)) if (total_a + total_b) > 0 else 1.0

    return {
        "sentences": len(annotator_a),
        "tokens": len(flat_a),
        "entity_positions_union": len(ent_a),
        "cohen_kappa_all_tokens": kappa_all,
        "cohen_kappa_entity_only": kappa_ent,
        "strict_span_pairwise_f1": span_f1,
        "span_matches": span_matches,
        "spans_a": total_a,
        "spans_b": total_b,
        "disagreements": disagreements,
    }
