"""Controlled Devanagari Orthographic Perturbation Engine (Module 4).

Seven perturbation families aligned with Mundotiya et al. (arXiv:2009.06451v1) §3.3:
  1. standard          (identity control)
  2. vowel_length      (ि<->ी, ु<->ू)
  3. nasalization      (ँ<->ं, or chandrabindu/anusvara drop)
  4. substitution      (व<->ब, श/ष->स, ड़/ढ़->ड/ढ, नुक्ता strip)
  5. clitic_fusion     (fused enclitics / postpositions onto entity final token)
  6. dialectal_variant (curated lexicon-driven BMM variants, extensible by linguists)
  7. mixed_nonstandard (combines vowel_length + substitution + optional nasal drop)

Every edit preserves token count (except explicit postposition fusion, which updates
`ner_tags` identically) and emits an audit log with `"approved": null` for mandatory
native-speaker linguistic validation before claiming paper-level robustness results.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from robustness.clitics.clitic_rules import CLITIC_RULES, attach_clitic_to_token, fuse_detached_postposition

# Curated starter dialectal/spelling lexicon grounded in Mundotiya et al. §3.3 examples
DIALECTAL_VARIANTS: dict[str, list[str]] = {
    "सरस्वती": ["सुरसविया", "सारोसविया", "सरसवतिया"],
    "बनारस": ["बनारसवा", "बणारस"],
    "पटना": ["पटनवा"],
    "राम": ["रमुआ", "रामवा"],
    "लड़की": ["लइकी", "लइकिया"],
    "लड़का": ["लइका", "लइकवा"],
    "शकुंतला": ["सकुंतला", "सकुनतला"],
    "विश्वविद्यालय": ["बिसबबिद्यालय", "विसवबिद्यालय"],
}

VOWEL_SWAPS = {"\u093f": "\u0940", "\u0940": "\u093f", "\u0941": "\u0942", "\u0942": "\u0941"}  # ि<->ी, ु<->ू
CONS_SUBS = {
    "व": "ब",
    "श": "स",
    "ष": "स",
    "\u093c": "",  # strip nukta (क़->क, ज़->ज, ड़->ड)
}


def _apply_vowel_length(word: str) -> str:
    for i in range(len(word) - 1, -1, -1):
        ch = word[i]
        if ch in VOWEL_SWAPS:
            return word[:i] + VOWEL_SWAPS[ch] + word[i + 1 :]
    return word


def _apply_nasalization(word: str, mode: str = "toggle_or_drop") -> str:
    if "\u0901" in word:  # chandrabindu ँ -> anusvara ं or drop
        return word.replace("\u0901", "\u0902" if mode == "normalize" else "", 1)
    if "\u0902" in word:  # anusvara ं -> drop
        return word.replace("\u0902", "", 1)
    return word


def _apply_substitutions(word: str) -> str:
    out = word
    for src, dst in CONS_SUBS.items():
        if src in out:
            out = out.replace(src, dst)
    return out


def perturb_sentence(
    tokens: list[str],
    ner_tags: list[str],
    family: str,
    lang: str = "bho_Deva",
    entity_only: bool = True,
    seed: int = 42,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Apply a single perturbation family while strictly maintaining BIO span alignment."""
    if family == "standard":
        return list(tokens), list(ner_tags), []

    if family == "clitic_fusion":
        # First fuse any detached postpositions; if none fused, attach a language-valid emphatic rule to first entity
        new_toks, new_tags, edits = fuse_detached_postposition(tokens, ner_tags)
        if not edits:
            rng = random.Random(seed)
            valid_rules = [r for r in CLITIC_RULES if lang in r.langs]
            for i, (tok, tag) in enumerate(zip(new_toks, new_tags)):
                if tag.startswith("B-"):
                    lbl = tag[2:]
                    # Only target last token of span
                    is_end = (i + 1 == len(new_tags)) or (not new_tags[i + 1].startswith("I-"))
                    if not is_end:
                        continue
                    cands = [r for r in valid_rules if lbl in r.applies_to_labels]
                    if cands:
                        rule = rng.choice(cands)
                        fused = attach_clitic_to_token(tok, rule.suffix)
                        if fused != tok:
                            edits.append({"rule": rule.rule_id, "orig": tok, "perturbed": fused, "label": lbl, "approved": None})
                            new_toks[i] = fused
                            break
        return new_toks, new_tags, edits

    new_toks = list(tokens)
    new_tags = list(ner_tags)
    edits: list[dict[str, Any]] = []

    for i, (tok, tag) in enumerate(zip(tokens, ner_tags)):
        if entity_only and tag == "O":
            continue
        lbl = tag[2:] if tag != "O" else "O"
        cand = tok
        if family == "vowel_length":
            cand = _apply_vowel_length(tok)
        elif family == "nasalization":
            cand = _apply_nasalization(tok)
        elif family == "substitution":
            cand = _apply_substitutions(tok)
        elif family == "dialectal_variant":
            if tok in DIALECTAL_VARIANTS:
                cand = DIALECTAL_VARIANTS[tok][0]
        elif family == "mixed_nonstandard":
            cand = _apply_vowel_length(_apply_substitutions(_apply_nasalization(tok)))
        else:
            raise ValueError(f"Unknown perturbation family: {family!r}")

        if cand != tok:
            new_toks[i] = cand
            edits.append({
                "rule": family,
                "token_idx": i,
                "orig": tok,
                "perturbed": cand,
                "label": lbl,
                "approved": None,
            })

    return new_toks, new_tags, edits


def export_validation_sheet(all_edits: list[dict[str, Any]], out_csv: Path) -> int:
    """Export deduplicated perturbation pairs for native-speaker sign-off (`approved`: Y/N)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str, str]] = set()
    rows = []
    for e in all_edits:
        key = (e.get("rule", ""), e.get("orig", ""), e.get("perturbed", ""))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "rule": key[0],
            "label": e.get("label", ""),
            "original": key[1],
            "perturbed": key[2],
            "native_speaker_valid": "",
            "notes": "",
        })
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule", "label", "original", "perturbed", "native_speaker_valid", "notes"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)
