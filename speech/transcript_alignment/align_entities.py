"""Word-level Levenshtein alignment & SLUE/Earnings-21-style ASR-to-NER error taxonomy.

Separates downstream spoken-NER errors caused by:
  - ASR_DELETION            (gold entity tokens deleted by ASR)
  - ORTH_VARIANT_ASR_SUB    (ASR altered Devanagari spelling only: ि/ी, ु/ू, व/ब, श/ष/स, ँ/ं, nukta)
  - INTERNAL_ASR_SUB        (non-equivalent lexical substitution inside gold entity)
  - INTERNAL_ASR_INS        (insertion inside gold entity span)
  - RECOVERED_EXACT         (ASR clean AND NER predicted exact span & label)
  - NER_TYPE_ERROR          (ASR preserved entity cleanly, NER predicted wrong label)
  - NER_BOUNDARY_ERROR      (ASR preserved entity cleanly, NER overlapped wrong boundary)
  - NER_MISS_ON_CLEAN_ASR   (ASR preserved entity cleanly, NER missed it completely)
  - SPURIOUS_ASR_ENTITY     (predicted entity on ASR hypothesis with no matching gold entity)

Scoring invariants enforced via three-pass one-to-one matching (exact -> type -> boundary):
  - Each predicted span matches at most one gold span (no double-counting, spurious >= 0, P/R/F1 <= 1).
  - Exact boundary matches take priority over partial boundary overlaps regardless of span order.
  - `RECOVERED_STRICT_TEXT` requires `ASR_CLEAN` + exact span + exact label.
  - `RECOVERED_ORTH_TOLERANT` allows `ASR_CLEAN` or `ORTH_VARIANT_ASR_SUB` + exact span + exact label.
  - Corrupted spans (`INTERNAL_ASR_SUB`, `INTERNAL_ASR_INS`, `ASR_DELETION`) are NEVER credited as
    strict or orth-tolerant true positives; they are tracked separately under `RECOVERED_PROJECTED_SPAN`.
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


def word_edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """Return (edit_errors, ref_token_count) for corpus-weighted WER."""
    ops = align_tokens(ref, hyp)
    errs = sum(1 for op, _, _ in ops if op != "EQ")
    return errs, len(ref)


def compute_wer(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    errs, n_ref = word_edit_counts(ref, hyp)
    return errs / n_ref


def compute_orth_normalized_wer(ref: list[str], hyp: list[str], fold_virama: bool = False) -> float:
    r_n = [w for w in (normalize_devanagari_orth(x, fold_virama=fold_virama) for x in ref) if w]
    h_n = [w for w in (normalize_devanagari_orth(x, fold_virama=fold_virama) for x in hyp) if w]
    return compute_wer(r_n, h_n)


def decompose_utterance_entity_errors(
    ref_tokens: list[str],
    ref_tags: list[str],
    hyp_tokens: list[str],
    hyp_pred_tags: list[str],
    fold_virama: bool = False,
) -> dict[str, Any]:
    """Classify every gold entity (strict one-to-one matching) and spurious ASR prediction."""
    if len(ref_tokens) != len(ref_tags):
        raise ValueError(f"Reference token/tag length mismatch: {len(ref_tokens)} vs {len(ref_tags)}")
    if len(hyp_tokens) != len(hyp_pred_tags):
        raise ValueError(f"Hypothesis token/tag length mismatch: {len(hyp_tokens)} vs {len(hyp_pred_tags)}")

    ops = align_tokens(ref_tokens, hyp_tokens)
    ref_to_hyp: dict[int, tuple[str, int | None]] = {}
    for op, ri, hi in ops:
        if ri is not None:
            ref_to_hyp[ri] = (op, hi)

    gold_spans = bio_to_spans(ref_tags, ref_tokens)
    pred_spans = bio_to_spans(hyp_pred_tags, hyp_tokens)

    # Pre-classify ASR status and projected hypothesis span for each gold entity
    gold_info: list[dict[str, Any]] = []
    for gs in gold_spans:
        r_start, r_end, g_lbl = gs["start"], gs["end"], gs["label"]
        token_ops = [ref_to_hyp[k] for k in range(r_start, r_end)]
        hyp_indices = [hi for _, hi in token_ops if hi is not None]
        raw_ops = [op for op, _ in token_ops]

        has_internal_ins = False
        if len(hyp_indices) >= 2:
            lo_h, hi_h = min(hyp_indices), max(hyp_indices)
            has_internal_ins = any(
                op == "INS" and hi is not None and lo_h < hi < hi_h
                for op, _, hi in ops
            )

        asr_clean = all(op == "EQ" for op in raw_ops) and not has_internal_ins
        if "DEL" in raw_ops:
            asr_cat = "ASR_DELETION"
        elif "SUB" in raw_ops:
            sub_pairs = [
                (ref_tokens[k], hyp_tokens[hi])
                for k in range(r_start, r_end)
                for op, hi in [ref_to_hyp[k]]
                if op == "SUB" and hi is not None
            ]
            if sub_pairs and all(
                normalize_devanagari_orth(a, fold_virama=fold_virama)
                == normalize_devanagari_orth(b, fold_virama=fold_virama)
                for a, b in sub_pairs
            ):
                asr_cat = "ORTH_VARIANT_ASR_SUB"
            else:
                asr_cat = "INTERNAL_ASR_SUB"
        elif has_internal_ins:
            asr_cat = "INTERNAL_ASR_INS"
        else:
            asr_cat = "ASR_CLEAN"

        proj_bounds = (min(hyp_indices), max(hyp_indices) + 1) if hyp_indices else None
        gold_info.append({
            "gold": gs,
            "asr_clean": asr_clean,
            "asr_cat": asr_cat,
            "proj_bounds": proj_bounds,
            "pred_match_cat": "NO_MATCH",
            "matched_pred_idx": None,
        })

    # Three-pass exclusive one-to-one matching (exact -> type error -> boundary overlap)
    matched_gold: set[int] = set()
    matched_preds: set[int] = set()

    # Pass 1: Exact projected boundary AND matching label
    for gi, info in enumerate(gold_info):
        pb = info["proj_bounds"]
        if pb is None:
            continue
        g_lbl = info["gold"]["label"]
        for pi, ps in enumerate(pred_spans):
            if pi in matched_preds:
                continue
            if (ps["start"], ps["end"]) == pb and ps["label"] == g_lbl:
                matched_gold.add(gi)
                matched_preds.add(pi)
                info["pred_match_cat"] = "EXACT"
                info["matched_pred_idx"] = pi
                break

    # Pass 2: Exact projected boundary AND wrong label
    for gi, info in enumerate(gold_info):
        if gi in matched_gold or info["proj_bounds"] is None:
            continue
        pb = info["proj_bounds"]
        for pi, ps in enumerate(pred_spans):
            if pi in matched_preds:
                continue
            if (ps["start"], ps["end"]) == pb:
                matched_gold.add(gi)
                matched_preds.add(pi)
                info["pred_match_cat"] = "TYPE_ERR"
                info["matched_pred_idx"] = pi
                break

    # Pass 3: Overlapping boundary mismatch
    for gi, info in enumerate(gold_info):
        if gi in matched_gold or info["proj_bounds"] is None:
            continue
        pb = info["proj_bounds"]
        for pi, ps in enumerate(pred_spans):
            if pi in matched_preds:
                continue
            if max(ps["start"], pb[0]) < min(ps["end"], pb[1]):
                matched_gold.add(gi)
                matched_preds.add(pi)
                info["pred_match_cat"] = "BOUNDARY_ERR"
                info["matched_pred_idx"] = pi
                break

    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for info in gold_info:
        asr_cat = info["asr_cat"]
        pred_match_cat = info["pred_match_cat"]
        if info["asr_clean"]:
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
            counts["RECOVERED_PROJECTED_SPAN"] += 1
            if asr_cat == "ASR_CLEAN":
                counts["RECOVERED_STRICT_TEXT"] += 1
            if asr_cat in ("ASR_CLEAN", "ORTH_VARIANT_ASR_SUB"):
                counts["RECOVERED_ORTH_TOLERANT"] += 1

        examples.append({
            "gold_text": info["gold"].get("text", ""),
            "label": info["gold"]["label"],
            "asr_status": asr_cat,
            "ner_status": pred_match_cat,
            "outcome": outcome,
        })

    spurious = len(pred_spans) - len(matched_preds)
    counts["SPURIOUS_ASR_ENTITY"] += spurious

    raw_errs = sum(1 for op, _, _ in ops if op != "EQ")
    r_n = [w for w in (normalize_devanagari_orth(x, fold_virama=fold_virama) for x in ref_tokens) if w]
    h_n = [w for w in (normalize_devanagari_orth(x, fold_virama=fold_virama) for x in hyp_tokens) if w]
    orth_errs, orth_ref_len = word_edit_counts(r_n, h_n)

    return {
        "wer": compute_wer(ref_tokens, hyp_tokens),
        "orth_norm_wer": compute_orth_normalized_wer(ref_tokens, hyp_tokens, fold_virama=fold_virama),
        "wer_errors": raw_errs,
        "ref_token_count": len(ref_tokens),
        "orth_wer_errors": orth_errs,
        "orth_ref_token_count": orth_ref_len,
        "gold_entities": len(gold_spans),
        "pred_entities": len(pred_spans),
        "counts": dict(counts),
        "details": examples,
    }
