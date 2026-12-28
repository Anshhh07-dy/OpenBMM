"""Spoken NER evaluator: Gold-Transcript vs. ASR-Transcript entity preservation & ΔF1 (Module 6).

Reports three non-conflated ASR entity metrics:
  - `strict_asr_ner`: TP requires `ASR_CLEAN` + exact span + exact label (apples-to-apples w/ gold).
  - `orth_tolerant_asr_ner`: TP allows `ASR_CLEAN` or `ORTH_VARIANT_ASR_SUB` + exact span + label.
  - `projected_span_diagnostic`: diagnostic upper bound allowing corrupted spans (e.g., substituted
    or partially deleted entities) — NEVER treat as true entity recovery.
Also reports both corpus-weighted WER (`corpus_wer`) and utterance-mean WER (`mean_wer`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from datasets.annotations.format_converters import read_jsonl
from evaluation.span_metrics.scorers import evaluate_strict_spans
from speech.transcript_alignment.align_entities import decompose_utterance_entity_errors


def _prf(tp: int, pred_total: int, gold_total: int) -> dict[str, float]:
    p = tp / pred_total if pred_total else 0.0
    r = tp / gold_total if gold_total else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def evaluate_spoken_ner_corpus(
    records: list[dict[str, Any]],
    fold_virama: bool = False,
) -> dict[str, Any]:
    """Each record requires: `tokens`, `ner_tags`, `gold_pred_tags`, `asr_tokens`, `asr_pred_tags`."""
    gold_true = [r["ner_tags"] for r in records]
    gold_pred = [r["gold_pred_tags"] for r in records]
    gold_metrics = evaluate_strict_spans(gold_true, gold_pred)

    agg_counts: Counter[str] = Counter()
    wers: list[float] = []
    orth_wers: list[float] = []
    ent_wers: list[float] = []
    utt_recalls_strict: list[float] = []
    utt_recalls_orth: list[float] = []

    total_wer_errs = 0
    total_ref_toks = 0
    total_orth_errs = 0
    total_orth_ref_toks = 0

    total_gold_ents = 0
    total_asr_pred_ents = 0
    total_strict_tp = 0
    total_orth_tp = 0
    total_proj_tp = 0
    total_orth_sub = 0
    total_orth_sub_recovered = 0

    for r in records:
        dec = decompose_utterance_entity_errors(
            r["tokens"], r["ner_tags"], r["asr_tokens"], r["asr_pred_tags"], fold_virama=fold_virama
        )
        agg_counts.update(dec["counts"])
        wers.append(dec["wer"])
        orth_wers.append(dec["orth_norm_wer"])
        total_wer_errs += dec["wer_errors"]
        total_ref_toks += dec["ref_token_count"]
        total_orth_errs += dec["orth_wer_errors"]
        total_orth_ref_toks += dec["orth_ref_token_count"]

        total_gold_ents += dec["gold_entities"]
        total_asr_pred_ents += dec["pred_entities"]
        st_k = dec["counts"].get("RECOVERED_STRICT_TEXT", 0)
        ot_k = dec["counts"].get("RECOVERED_ORTH_TOLERANT", 0)
        pj_k = dec["counts"].get("RECOVERED_PROJECTED_SPAN", 0)
        total_strict_tp += st_k
        total_orth_tp += ot_k
        total_proj_tp += pj_k
        total_orth_sub += dec["counts"].get("ORTH_VARIANT_ASR_SUB", 0)
        total_orth_sub_recovered += dec["counts"].get("ORTH_VARIANT_ASR_SUB__EXACT", 0)
        if dec["gold_entities"] > 0:
            ent_wers.append(dec["wer"])
            utt_recalls_strict.append(st_k / dec["gold_entities"])
            utt_recalls_orth.append(ot_k / dec["gold_entities"])

    strict_prf = _prf(total_strict_tp, total_asr_pred_ents, total_gold_ents)
    orth_prf = _prf(total_orth_tp, total_asr_pred_ents, total_gold_ents)
    proj_prf = _prf(total_proj_tp, total_asr_pred_ents, total_gold_ents)

    wer_corr = None
    if len(utt_recalls_orth) >= 3 and len(set(ent_wers)) >= 2 and len(set(utt_recalls_orth)) >= 2:
        rho, p_val = spearmanr(ent_wers, utt_recalls_orth)
        wer_corr = {"spearman_rho": float(rho), "p_value": float(p_val)}

    return {
        "utterances": len(records),
        "corpus_wer": (total_wer_errs / total_ref_toks) if total_ref_toks else 0.0,
        "corpus_orth_norm_wer": (total_orth_errs / total_orth_ref_toks) if total_orth_ref_toks else 0.0,
        "mean_wer": float(np.mean(wers)) if wers else 0.0,
        "mean_orth_norm_wer": float(np.mean(orth_wers)) if orth_wers else 0.0,
        "gold_transcript_ner": {
            "micro_precision": gold_metrics["micro_precision"],
            "micro_recall": gold_metrics["micro_recall"],
            "micro_f1": gold_metrics["micro_f1"],
        },
        "strict_asr_ner": strict_prf,
        "orth_tolerant_asr_ner": orth_prf,
        "projected_span_diagnostic": proj_prf,
        "downstream_delta_f1": gold_metrics["micro_f1"] - strict_prf["f1"],
        "downstream_delta_f1_orth_tolerant": gold_metrics["micro_f1"] - orth_prf["f1"],
        "orth_variant_asr_sub_count": total_orth_sub,
        "orth_variant_asr_sub_exact_recovery_rate": (
            total_orth_sub_recovered / total_orth_sub if total_orth_sub else None
        ),
        "error_counts": dict(agg_counts),
        "wer_vs_entity_recall_spearman": wer_corr,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--fold-virama", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rep = evaluate_spoken_ner_corpus(read_jsonl(args.input), fold_virama=args.fold_virama)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
