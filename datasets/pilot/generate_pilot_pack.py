"""Generate annotator-ready pilot packs (100-200 sentences/language, blind + dual-annotator).

Splits an unlabeled JSONL pool into:
  - annotator_A.tsv / annotator_B.tsv (INCEpTION WebAnno TSV 3.3)
  - pilot_manifest.json (tracks blind-slice hashes & dual-annotation overlap)
Use `--synthetic-demo` only to verify tooling without external downloads.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets.annotations.format_converters import read_jsonl, tokenize_devanagari, write_inception_tsv, write_jsonl

SYNTHETIC_DEMO_SENTENCES = [
    ("bho_Deva", "सुरेन्द्रवो पटना स्टेशन से सबेरे रेलगाड़ी पकड़ के दिल्ली गइले ।"),
    ("bho_Deva", "एह साल छठ पूजा पर बिहार सरकार ₹२,००० के मदद दिहलस ।"),
    ("bho_Deva", "सोनलो बनारस हिन्दू विश्वविद्यालय में सावन महीना में पढ़े गइल ।"),
    ("mai_Deva", "मैथिलीक प्रसिद्ध कथाकार रामकिशन दरभंगा में १४ जनवरी के रहथिन ।"),
    ("mai_Deva", "मिथिला में सामा-चकेवा आ होली बड़ उत्साह सँ मनाएल जाइत अछि ।"),
    ("mag_Deva", "गया में किसान धान के खुरपका रोग से ५ किलो नुकसान भेलइ ।"),
    ("mag_Deva", "विमला बैंक से ₹५०० रुपया निकाल के राजगीर चल गेलइ ।"),
]


def build_pilot_pack(
    records: list[dict],
    out_dir: Path,
    sample_size: int = 150,
    dual_ratio: float = 1.0,
    seed: int = 42,
) -> dict:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sample-size", type=int, default=150)
    p.add_argument("--dual-ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-demo", action="store_true")
    args = p.parse_args()

    if args.synthetic_demo:
        recs = []
        for i, (lang, txt) in enumerate(SYNTHETIC_DEMO_SENTENCES):
            toks = tokenize_devanagari(txt)
            recs.append({
                "id": f"SYNTH_DEMO_{i:03d}_{lang}",
                "lang": lang,
                "source": "SYNTHETIC_TOOLING_DEMO",
                "text": txt,
                "tokens": toks,
                "ner_tags": ["O"] * len(toks),
            })
    else:
        if args.input is None:
            raise ValueError("Provide --input JSONL or --synthetic-demo")
        recs = read_jsonl(args.input)

    manifest = build_pilot_pack(recs, args.out_dir, args.sample_size, args.dual_ratio, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
