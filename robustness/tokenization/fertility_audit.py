"""Subword fertility & tokenizer fragmentation analyzer (Module 4 / Indic Token Tax).

Computes per-language and per-entity:
  - Sentence fertility (subwords per whitespace word)
  - Entity fertility (subwords per entity token)
  - Multi-piece rate (fraction of entity tokens split into >=2 subwords)
  - English-parity ratio (when parallel English sentences are supplied)
  - Spearman rank correlation between entity fertility and boundary-error rate
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import spearmanr

from datasets.annotations.format_converters import bio_to_spans


def compute_fertility_stats(
    records: list[dict],
    encode_word: Callable[[str], list[str]],
    english_parallel_counts: list[int] | None = None,
) -> dict:
    word_counts = 0
    subword_counts = 0
    ent_word_counts = 0
    ent_subword_counts = 0
    ent_multipiece = 0
    per_sent_subwords: list[int] = []
    per_entity_fert: list[float] = []

    for rec in records:
        toks = rec["tokens"]
        tags = rec.get("ner_tags", ["O"] * len(toks))
        sent_sw = 0
        tok_lens: list[int] = []
        for tok, tag in zip(toks, tags):
            pieces = encode_word(tok)
            k = max(1, len(pieces))
            tok_lens.append(k)
            sent_sw += k
            word_counts += 1
            subword_counts += k
            if tag != "O":
                ent_word_counts += 1
                ent_subword_counts += k
                if k >= 2:
                    ent_multipiece += 1
        per_sent_subwords.append(sent_sw)

        for sp in bio_to_spans(tags):
            span_len = max(1, sp["end"] - sp["start"])
            span_sw = sum(tok_lens[sp["start"] : sp["end"]])
            per_entity_fert.append(span_sw / span_len)

    parity = None
    if english_parallel_counts and len(english_parallel_counts) == len(per_sent_subwords):
        en_sum = sum(english_parallel_counts)
        parity = (sum(per_sent_subwords) / en_sum) if en_sum > 0 else None

    return {
        "total_words": word_counts,
        "total_subwords": subword_counts,
        "sentence_fertility_subwords_per_word": (subword_counts / word_counts) if word_counts else 0.0,
        "entity_fertility_subwords_per_word": (ent_subword_counts / ent_word_counts) if ent_word_counts else 0.0,
        "entity_multipiece_rate": (ent_multipiece / ent_word_counts) if ent_word_counts else 0.0,
        "english_parity_ratio": parity,
        "per_entity_fertility": per_entity_fert,
    }


def correlate_fertility_with_boundary_errors(
    records: list[dict],
    predictions: list[list[str]],
    encode_word: Callable[[str], list[str]],
) -> dict:
    """Spearman correlation between entity subword fertility and exact-boundary miss (0/1)."""
    fertilities: list[float] = []
    boundary_misses: list[int] = []

    for rec, pred_tags in zip(records, predictions):
        toks = rec["tokens"]
        tok_lens = [max(1, len(encode_word(t))) for t in toks]
        pred_bounds = {(s["start"], s["end"]) for s in bio_to_spans(pred_tags)}
        for sp in bio_to_spans(rec["ner_tags"]):
            span_sw = sum(tok_lens[sp["start"] : sp["end"]])
            fertilities.append(span_sw / max(1, sp["end"] - sp["start"]))
            boundary_misses.append(0 if (sp["start"], sp["end"]) in pred_bounds else 1)

    if len(fertilities) < 3 or len(set(boundary_misses)) < 2 or len(set(fertilities)) < 2:
        return {"n_entities": len(fertilities), "spearman_rho": None, "p_value": None, "note": "Insufficient variance"}

    rho, p_val = spearmanr(fertilities, boundary_misses)
    return {
        "n_entities": len(fertilities),
        "mean_fertility_hit": float(np.mean([f for f, e in zip(fertilities, boundary_misses) if e == 0])),
        "mean_fertility_miss": float(np.mean([f for f, e in zip(fertilities, boundary_misses) if e == 1])),
        "spearman_rho": float(rho),
        "p_value": float(p_val),
    }
