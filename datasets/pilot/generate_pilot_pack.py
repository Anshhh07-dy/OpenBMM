"""Generate annotator-ready pilot packs (150 sentences/language, blind + dual-annotator).

When invoked with `--live-bmm-pilot`, builds a 450-sentence pack across:
  - bho_Deva (75 HPLT v3.0 CC0-1.0 + 75 Wikipedia CC-BY-SA-4.0 = 150)
  - mai_Deva (75 HPLT v3.0 CC0-1.0 + 75 Wikipedia CC-BY-SA-4.0 = 150)
  - mag_Deva (75 HPLT v3.0 CC0-1.0 + 75 Wikipedia CC-BY-SA-4.0 = 150)

Keeps HPLT (CC0-1.0) and Wikipedia (CC-BY-SA-4.0) strictly separated into
distinct subdirectories (`hplt_cc0/` and `wikipedia_cc_by_sa/`) with:
  - full provenance JSONL (`dataset_id`, `source_url`, `source_title`, `quality_bucket`,
    `license`, `language_verification_status`, `deva_char_ratio`)
  - blind INCEpTION WebAnno TSV 3.3 files for Annotator A and Annotator B (100% overlap)
  - native-speaker language/quality verification CSV sheet
  - source-specific manifest & README_PROVENANCE.md

Use `--synthetic-demo` only to verify tooling offline.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets.annotations.format_converters import read_jsonl, tokenize_devanagari, write_inception_tsv, write_jsonl
from datasets.native.open_corpus_sampler import (
    fetch_hplt_v3_sample_docs,
    fetch_wikipedia_docs,
    filter_and_dedup_docs,
)

SYNTHETIC_DEMO_SENTENCES = [
    ("bho_Deva", "सुरेन्द्रवो पटना स्टेशन से सबेरे रेलगाड़ी पकड़ के दिल्ली गइले ।"),
    ("bho_Deva", "एह साल छठ पूजा पर बिहार सरकार ₹२,००० के मदद दिहलस ।"),
    ("bho_Deva", "सोनलो बनारस हिन्दू विश्वविद्यालय में सावन महीना में पढ़े गइल ।"),
    ("mai_Deva", "मैथिलीक प्रसिद्ध कथाकार रामकिशन दरभंगा में १४ जनवरी के रहथिन ।"),
    ("mai_Deva", "मिथिला में सामा-चकेवा आ होली बड़ उत्साह सँ मनाएल जाइत अछि ।"),
    ("mag_Deva", "गया में किसान धान के खुरपका रोग से ५ किलो नुकसान भेलइ ।"),
    ("mag_Deva", "विमला बैंक से ₹५०० रुपया निकाल के राजगीर चल गेलइ ।"),
]


def _write_verification_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "lang",
        "source",
        "dataset_id",
        "license",
        "source_title",
        "quality_bucket",
        "source_url",
        "deva_char_ratio",
        "language_verification_status",
        "text",
        "native_is_target_lang",
        "native_contains_entity",
        "native_ambiguity_flag",
        "native_notes",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({
                "id": r["id"],
                "lang": r.get("lang", ""),
                "source": r.get("source", ""),
                "dataset_id": r.get("dataset_id", ""),
                "license": r.get("license", ""),
                "source_title": r.get("source_title", ""),
                "quality_bucket": "" if r.get("quality_bucket") is None else r.get("quality_bucket"),
                "source_url": r.get("source_url", ""),
                "deva_char_ratio": r.get("deva_char_ratio", ""),
                "language_verification_status": r.get("language_verification_status", "unverified_upstream_lid"),
                "text": r.get("text", " ".join(r.get("tokens", []))),
                "native_is_target_lang": "",
                "native_contains_entity": "",
                "native_ambiguity_flag": "",
                "native_notes": "",
            })


def build_pilot_pack(
    records: list[dict],
    out_dir: Path,
    sample_size: int = 150,
    dual_ratio: float = 1.0,
    seed: int = 42,
) -> dict:
    """Backwards-compatible single-pool pilot builder."""
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    selected = pool[: min(sample_size, len(pool))]
    dual_n = max(1, int(round(len(selected) * dual_ratio)))
    dual_slice = selected[:dual_n]
    single_slice = selected[dual_n:]
    half = len(single_slice) // 2
    a_records = dual_slice + single_slice[:half]
    b_records = dual_slice + single_slice[half:]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "pilot_pool.jsonl", selected)
    write_inception_tsv(out_dir / "annotator_A.tsv", a_records)
    write_inception_tsv(out_dir / "annotator_B.tsv", b_records)
    _write_verification_csv(selected, out_dir / "provenance_and_lid_check.csv")

    manifest = {
        "seed": seed,
        "total_selected": len(selected),
        "dual_annotated_count": len(dual_slice),
        "dual_ids": [r["id"] for r in dual_slice],
        "annotator_A_count": len(a_records),
        "annotator_B_count": len(b_records),
        "blind_unassisted": True,
    }
    (out_dir / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_live_bmm_pilot(
    out_dir: Path,
    per_source: int = 75,
    seed: int = 42,
) -> dict[str, Any]:
    """Fetch and export 450-sentence (3 langs x 2 separate licensed sources) pilot pack."""
    out_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary: dict[str, Any] = {
        "created_at_utc": created_at,
        "seed": seed,
        "target_per_source_per_lang": per_source,
        "blind_unassisted": True,
        "preseeded": False,
        "license_separation_policy": (
            "HPLT v3.0 (CC0-1.0) and Wikipedia (CC-BY-SA-4.0) are stored in separate subdirectories. "
            "Do NOT merge them under a single permissive license; any combined archive inherits CC-BY-SA-4.0."
        ),
        "languages": {},
    }

    for lang in ("bho_Deva", "mai_Deva", "mag_Deva"):
        global_seen: set[str] = set()
        lang_dir = out_dir / lang

        # 1. HPLT v3.0 (CC0-1.0)
        hplt_docs = fetch_hplt_v3_sample_docs(lang, min_quality=5)
        hplt_recs = filter_and_dedup_docs(
            hplt_docs,
            lang=lang,
            source="HPLT-v3.0",
            license_id="CC0-1.0",
            min_tokens=6,
            max_tokens=40,
            min_deva_ratio=0.85,
            max_sentences=per_source,
            max_per_doc=15,
            seed=seed,
            global_seen=global_seen,
            blind_gold_required=True,
        )
        # Fallback if strict per-doc cap yielded < per_source
        if len(hplt_recs) < per_source:
            existing_ids = {r["id"] for r in hplt_recs}
            extra = filter_and_dedup_docs(
                hplt_docs,
                lang=lang,
                source="HPLT-v3.0",
                license_id="CC0-1.0",
                min_tokens=6,
                max_tokens=45,
                min_deva_ratio=0.82,
                max_sentences=per_source - len(hplt_recs),
                max_per_doc=None,
                seed=seed + 1,
                global_seen=global_seen,
                blind_gold_required=True,
            )
            hplt_recs.extend([r for r in extra if r["id"] not in existing_ids])

        # 2. Wikipedia (CC-BY-SA-4.0)
        wiki_recs: list[dict[str, Any]] = []
        seen_wiki_ids: set[str] = set()
        for attempt in range(4):
            need = per_source - len(wiki_recs)
            if need <= 0:
                break
            wiki_docs = fetch_wikipedia_docs(lang, n_articles=90 if attempt == 0 else 60)
            extra_w = filter_and_dedup_docs(
                wiki_docs,
                lang=lang,
                source="Wikipedia",
                license_id="CC-BY-SA-4.0",
                min_tokens=6,
                max_tokens=40 if attempt < 2 else 45,
                min_deva_ratio=0.85 if attempt < 2 else 0.80,
                max_sentences=need,
                max_per_doc=3 if attempt < 2 else 4,
                seed=seed + attempt,
                global_seen=global_seen,
                blind_gold_required=True,
            )
            for rec in extra_w:
                if rec["id"] not in seen_wiki_ids and len(wiki_recs) < per_source:
                    seen_wiki_ids.add(rec["id"])
                    wiki_recs.append(rec)

        hplt_manifest = build_pilot_pack(hplt_recs, lang_dir / "hplt_cc0", sample_size=per_source, dual_ratio=1.0, seed=seed)
        wiki_manifest = build_pilot_pack(wiki_recs, lang_dir / "wikipedia_cc_by_sa", sample_size=per_source, dual_ratio=1.0, seed=seed)

        # Unique provenance source counts
        hplt_docs_used = len({r["source_title"] for r in hplt_recs})
        wiki_arts_used = len({r["source_title"] for r in wiki_recs})
        hplt_buckets: dict[str, int] = {}
        for r in hplt_recs:
            bk = str(r.get("quality_bucket"))
            hplt_buckets[bk] = hplt_buckets.get(bk, 0) + 1

        summary["languages"][lang] = {
            "total_sentences": hplt_manifest["total_selected"] + wiki_manifest["total_selected"],
            "hplt_cc0": {
                "license": "CC0-1.0",
                "count": hplt_manifest["total_selected"],
                "distinct_source_docs": hplt_docs_used,
                "quality_bucket_distribution": dict(sorted(hplt_buckets.items(), reverse=True)),
                "dual_annotated": hplt_manifest["dual_annotated_count"],
                "language_verification_status": "unverified_upstream_lid",
            },
            "wikipedia_cc_by_sa": {
                "license": "CC-BY-SA-4.0",
                "count": wiki_manifest["total_selected"],
                "distinct_articles": wiki_arts_used,
                "dual_annotated": wiki_manifest["dual_annotated_count"],
                "language_verification_status": "unverified_upstream_lid",
            },
        }

    (out_dir / "PILOT_MANIFEST.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Human-readable provenance & instructions README
    lines = [
        "# OpenBMM-NER Pilot Annotation Pack (v1 — 450 Unlabeled Sentences)",
        "",
        f"Generated: `{created_at}` | Seed: `{seed}` | Blind/unassisted: `true` | Dual-annotation overlap: `100%`",
        "",
        "## License Separation Policy",
        "Each language directory keeps upstream sources **strictly separated**:",
        "- `hplt_cc0/` — sampled from **HPLT v3.0** (`CC0-1.0` Public Domain Dedication).",
        "- `wikipedia_cc_by_sa/` — sampled from **Wikimedia** (`CC-BY-SA-4.0`; ShareAlike + attribution).",
        "",
        "Do **not** bundle both folders under a single CC0 or CC-BY-4.0 label. Any combined redistribution inherits `CC-BY-SA-4.0`.",
        "All records are marked `language_verification_status: unverified_upstream_lid` until native speakers verify language authenticity in `provenance_and_lid_check.csv`.",
        "",
        "## Counts Summary",
        "| Language | HPLT v3.0 (`CC0-1.0`) | Distinct HPLT Docs | Wikipedia (`CC-BY-SA-4.0`) | Distinct Articles | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    total_all = 0
    for lang, info in summary["languages"].items():
        h = info["hplt_cc0"]
        w = info["wikipedia_cc_by_sa"]
        total_all += info["total_sentences"]
        lines.append(f"| `{lang}` | {h['count']} | {h['distinct_source_docs']} | {w['count']} | {w['distinct_articles']} | **{info['total_sentences']}** |")
    lines.extend([
        f"| **Total** | — | — | — | — | **{total_all}** |",
        "",
        "## Annotator Workflow",
        "1. Import `annotator_A.tsv` and `annotator_B.tsv` separately into INCEpTION using `annotation/templates/inception_tagset.json`.",
        "2. Annotate blindly following `annotation/guidelines/annotation_guidelines_v1.md` (zero model pre-annotations).",
        "3. Fill `native_is_target_lang`, `native_contains_entity`, `native_ambiguity_flag`, and `native_notes` in `provenance_and_lid_check.csv`.",
        "4. Compute all-token Kappa, entity-only Kappa, and strict pairwise span F1 via `evaluation/agreement/iaa.py`, then adjudicate per `annotation/adjudication/adjudication_protocol.md`.",
    ])
    (out_dir / "README_PROVENANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sample-size", type=int, default=150)
    p.add_argument("--per-source", type=int, default=75)
    p.add_argument("--dual-ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-demo", action="store_true")
    p.add_argument("--live-bmm-pilot", action="store_true")
    args = p.parse_args()

    if args.live_bmm_pilot:
        summary = build_live_bmm_pilot(args.out_dir, per_source=args.per_source, seed=args.seed)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.synthetic_demo:
        recs = []
        for i, (lang, txt) in enumerate(SYNTHETIC_DEMO_SENTENCES):
            toks = tokenize_devanagari(txt)
            recs.append({
                "id": f"SYNTH_DEMO_{i:03d}_{lang}",
                "lang": lang,
                "source": "SYNTHETIC_TOOLING_DEMO",
                "dataset_id": "synthetic_demo",
                "license": "N/A-SYNTHETIC",
                "language_verification_status": "synthetic_demo",
                "text": txt,
                "tokens": toks,
                "ner_tags": ["O"] * len(toks),
            })
    else:
        if args.input is None:
            raise ValueError("Provide --input JSONL, --live-bmm-pilot, or --synthetic-demo")
        recs = read_jsonl(args.input)

    manifest = build_pilot_pack(recs, args.out_dir, args.sample_size, args.dual_ratio, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
