"""Word-level Levenshtein alignment & SLUE/Earnings-21-style ASR-to-NER error taxonomy.

Separates downstream spoken-NER errors caused by:
  - ASR_DELETION            (gold entity tokens deleted by ASR)
  - ORTH_VARIANT_ASR_SUB    (ASR altered Devanagari spelling only: ि/ी, ु/ू, व/ब, श/ष/स, ँ/ं, nukta)
  - INTERNAL_ASR_SUB        (non-equivalent lexical substitution inside gold entity)
  - INTERNAL_ASR_INS        (insertion inside gold entity span)
  - RECOVERED_EXACT         (ASR clean/aligned AND NER predicted exact span & label)
  - NER_TYPE_ERROR          (ASR preserved entity cleanly, NER predicted wrong label)
  - NER_BOUNDARY_ERROR      (ASR preserved entity cleanly, NER overlapped wrong boundary)
  - NER_MISS_ON_CLEAN_ASR   (ASR preserved entity cleanly, NER missed it completely)
  - SPURIOUS_ASR_ENTITY     (predicted entity on ASR hypothesis with no matching gold entity)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from datasets.annotations.format_converters import bio_to_spans


def normalize_devanagari_orth(text: str, fold_virama: bool = False) -> str:
    """Canonical phonetic-leaning Devanagari folding for detecting orthographic-only ASR diffs.

    By default preserves virama/halant (U+094D) to avoid over-collapsing distinct clusters;
    pass `fold_virama=True` for sensitivity analysis on schwa-insertion variants (e.g., स्व vs सव).
    """
    t = text
    t = t.replace("\u0940", "\u093f")  # ी -> ि
    t = t.replace("\u0942", "\u0941")  # ू -> ु
    t = t.replace("ब", "व")
    t = t.replace("श", "स").replace("ष", "स")
    t = t.replace("\u0901", "\u0902")  # ँ -> ं
    t = t.replace("\u093c", "")        # strip nukta
    if fold_virama:
        t = t.replace("\u094d", "")
    t = re.sub(r"[।॥,.;:!?\"'“”‘’]", "", t)
    return t.strip()


def align_tokens(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Optimal Levenshtein alignment returning list of (op, ref_idx, hyp_idx).

    op in {'EQ', 'SUB', 'DEL', 'INS'}.
    """
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = "DEL"
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = "INS"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            best = dp[i - 1][j - 1] + cost
            op = "EQ" if cost == 0 else "SUB"
            if dp[i - 1][j] + 1 < best:
                best = dp[i - 1][j] + 1
                op = "DEL"
            if dp[i][j - 1] + 1 < best:
                best = dp[i][j - 1] + 1
                op = "INS"
            dp[i][j] = best
            bt[i][j] = op

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("EQ", "SUB"):
            ops.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "DEL":
            ops.append(("DEL", i - 1, None))
            i -= 1
        else:
            ops.append(("INS", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def compute_wer(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    ops = align_tokens(ref, hyp)
    errs = sum(1 for op, _, _ in ops if op != "EQ")
    return errs / len(ref)


def compute_orth_normalized_wer(ref: list[str], hyp: list[str], fold_virama: bool = False) -> float:
    r_n = [normalize_devanagari_orth(w, fold_virama=fold_virama) for w in ref]
    h_n = [normalize_devanagari_orth(w, fold_virama=fold_virama) for w in hyp]
    r_n = [w for w in r_n if w]
    h_n = [w for w in h_n if w]
    return compute_wer(r_n, h_n)


def decompose_utterance_entity_errors(
    ref_tokens: list[str],
    ref_tags: list[str],
    hyp_tokens: list[str],
    hyp_pred_tags: list[str],
) -> dict[str, Any]:
    """Classify every gold entity and spurious ASR entity prediction."""
    ops = align_tokens(ref_tokens, hyp_tokens)
    ref_to_hyp: dict[int, tuple[str, int | None]] = {}
    for op, ri, hi in ops:
        if ri is not None:
            ref_to_hyp[ri] = (op, hi)

    gold_spans = bio_to_spans(ref_tags, ref_tokens)
    pred_spans = bio_to_spans(hyp_pred_tags, hyp_tokens)
    matched_preds: set[int] = set()
    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for gs in gold_spans:
        r_start, r_end, g_lbl = gs["start"], gs["end"], gs["label"]
        token_ops = [ref_to_hyp[k] for k in range(r_start, r_end)]
        hyp_indices = [hi for _, hi in token_ops if hi is not None]
        raw_ops = [op for op, _ in token_ops]

        # Check insertions strictly inside mapped hyp range
        has_internal_ins = False
        if len(hyp_indices) >= 2:
            lo_h, hi_h = min(hyp_indices), max(hyp_indices)
            ins_in_span = any(
                op == "INS" and hi is not None and lo_h < hi < hi_h
                for op, _, hi in ops
            )
            has_internal_ins = ins_in_span

        asr_clean = all(op == "EQ" for op in raw_ops) and not has_internal_ins
        if "DEL" in raw_ops:
            asr_cat = "ASR_DELETION"
        elif "SUB" in raw_ops:
            # Check whether every SUB pair is orthographically equivalent under Devanagari folding
            sub_pairs = [
                (ref_tokens[k], hyp_tokens[hi])
                for k in range(r_start, r_end)
                for op, hi in [ref_to_hyp[k]]
                if op == "SUB" and hi is not None
            ]
            if sub_pairs and all(normalize_devanagari_orth(a) == normalize_devanagari_orth(b) for a, b in sub_pairs):
                asr_cat = "ORTH_VARIANT_ASR_SUB"
            else:
                asr_cat = "INTERNAL_ASR_SUB"
        elif has_internal_ins:
            asr_cat = "INTERNAL_ASR_INS"
        else:
            asr_cat = "ASR_CLEAN"

        # Match against predicted spans on ASR transcript
        pred_match_cat = "NO_MATCH"
        if hyp_indices:
            proj_start, proj_end = min(hyp_indices), max(hyp_indices) + 1
            for pi, ps in enumerate(pred_spans):
                if ps["start"] == proj_start and ps["end"] == proj_end:
                    matched_preds.add(pi)
                    pred_match_cat = "EXACT" if ps["label"] == g_lbl else "TYPE_ERR"
                    break
            if pred_match_cat == "NO_MATCH":
                for pi, ps in enumerate(pred_spans):
                    if max(ps["start"], proj_start) < min(ps["end"], proj_end):
                        matched_preds.add(pi)
                        pred_match_cat = "BOUNDARY_ERR"
                        break

        if asr_clean:
            if pred_match_cat == "EXACT":
                outcome = "RECOVERED_EXACT"
            elif pred_match_cat == "TYPE_ERR":
                outcome = "NER_TYPE_ERROR"
            elif pred_match_cat == "BOUNDARY_ERR":
                outcome = "NER_BOUNDARY_ERROR"
            else:
                outcome = "NER_MISS_ON_CLEAN_ASR"
        else:
            outcome = f"{asr_cat}__{pred_match_cat}"
            counts[asr_cat] += 1

        counts[outcome] += 1
        if pred_match_cat == "EXACT":
            counts["RECOVERED_TOTAL_EXACT"] += 1
        examples.append({
            "gold_text": gs.get("text", ""),
            "label": g_lbl,
            "asr_status": asr_cat,
            "ner_status": pred_match_cat,
            "outcome": outcome,
        })

    spurious = len(pred_spans) - len(matched_preds)
    counts["SPURIOUS_ASR_ENTITY"] += spurious

    return {
        "wer": compute_wer(ref_tokens, hyp_tokens),
        "orth_norm_wer": compute_orth_normalized_wer(ref_tokens, hyp_tokens),
        "gold_entities": len(gold_spans),
        "pred_entities": len(pred_spans),
        "counts": dict(counts),
        "details": examples,
    }
