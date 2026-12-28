"""Spoken NER evaluator: Gold-Transcript vs. ASR-Transcript entity preservation & ΔF1 (Module 6)."""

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


def evaluate_spoken_ner_corpus(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Each record requires: `tokens`, `ner_tags`, `gold_pred_tags`, `asr_tokens`, `asr_pred_tags`."""
    gold_true = [r["ner_tags"] for r in records]
    gold_pred = [r["gold_pred_tags"] for r in records]
    gold_metrics = evaluate_strict_spans(gold_true, gold_pred)

    agg_counts: Counter[str] = Counter()
    wers: list[float] = []
    orth_wers: list[float] = []
    utt_recalls: list[float] = []
    total_gold_ents = 0
    total_asr_pred_ents = 0
    total_exact_recovered = 0
    total_orth_sub = 0
    total_orth_sub_recovered = 0

    for r in records:
        dec = decompose_utterance_entity_errors(
            r["tokens"], r["ner_tags"], r["asr_tokens"], r["asr_pred_tags"]
        )
        agg_counts.update(dec["counts"])
        wers.append(dec["wer"])
        orth_wers.append(dec["orth_norm_wer"])
        total_gold_ents += dec["gold_entities"]
        total_asr_pred_ents += dec["pred_entities"]
        rec_k = dec["counts"].get("RECOVERED_TOTAL_EXACT", 0)
        total_exact_recovered += rec_k
        total_orth_sub += dec["counts"].get("ORTH_VARIANT_ASR_SUB", 0)
        total_orth_sub_recovered += dec["counts"].get("ORTH_VARIANT_ASR_SUB__EXACT", 0)
        if dec["gold_entities"] > 0:
            utt_recalls.append(rec_k / dec["gold_entities"])

    asr_p = total_exact_recovered / total_asr_pred_ents if total_asr_pred_ents else 0.0
    asr_r = total_exact_recovered / total_gold_ents if total_gold_ents else 0.0
    asr_f1 = (2 * asr_p * asr_r / (asr_p + asr_r)) if (asr_p + asr_r) else 0.0

    # Utterance-level correlation between WER and entity recall (on utterances containing entities)
    ent_wers = [w for r, w in zip(records, wers) if any(t != "O" for t in r["ner_tags"])]
    wer_corr = None
    if len(utt_recalls) >= 3 and len(set(ent_wers)) >= 2 and len(set(utt_recalls)) >= 2:
        rho, p_val = spearmanr(ent_wers, utt_recalls)
        wer_corr = {"spearman_rho": float(rho), "p_value": float(p_val)}

    return {
        "utterances": len(records),
        "mean_wer": float(np.mean(wers)) if wers else 0.0,
        "mean_orth_norm_wer": float(np.mean(orth_wers)) if orth_wers else 0.0,
        "gold_transcript_ner": {
            "micro_precision": gold_metrics["micro_precision"],
            "micro_recall": gold_metrics["micro_recall"],
            "micro_f1": gold_metrics["micro_f1"],
        },
        "asr_transcript_ner": {
            "aligned_precision": asr_p,
            "aligned_recall": asr_r,
            "aligned_f1": asr_f1,
        },
        "downstream_delta_f1": gold_metrics["micro_f1"] - asr_f1,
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
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rep = evaluate_spoken_ner_corpus(read_jsonl(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
