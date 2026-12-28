"""Tier 1 Parallel Loader for FLORES+ (openlanguagedata/flores_plus, CC BY-SA 4.0).

Validates 4-way sentence alignment across hin_Deva, bho_Deva, mai_Deva, and mag_Deva.
Note: `openlanguagedata/flores_plus` is gated (`gated: auto`) on Hugging Face; accept
the dataset license once and authenticate with `huggingface-cli login` or `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets.annotations.format_converters import tokenize_devanagari, write_jsonl

TARGET_LANGS = ("hin_Deva", "bho_Deva", "mai_Deva", "mag_Deva")


def validate_alignment(lang_to_sentences: dict[str, list[str]]) -> int:
    counts = {k: len(v) for k, v in lang_to_sentences.items()}
    unique = set(counts.values())
    if len(unique) != 1:
        raise ValueError(f"Misaligned FLORES+ splits: {counts}")
    return next(iter(unique))


def build_parallel_records(
    lang_to_sentences: dict[str, list[str]],
    split: str,
    limit: int | None = None,
) -> list[dict]:
    n = validate_alignment(lang_to_sentences)
    take = min(n, limit) if limit is not None else n
    records: list[dict] = []
    for idx in range(take):
        for lang in TARGET_LANGS:
            if lang not in lang_to_sentences:
                continue
            text = lang_to_sentences[lang][idx].strip()
            tokens = tokenize_devanagari(text)
            records.append({
                "id": f"flores_{split}_{idx:04d}_{lang}",
                "aligned_id": f"flores_{split}_{idx:04d}",
                "lang": lang,
                "source": "openlanguagedata/flores_plus",
                "license": "CC-BY-SA-4.0",
                "split": split,
                "blind_gold_required": True,
                "text": text,
                "tokens": tokens,
                "ner_tags": ["O"] * len(tokens),
            })
    return records


def fetch_from_hf(split: str, limit: int | None, out_path: Path) -> None:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install `datasets` (see requirements-gpu.txt) to fetch FLORES+.") from exc

    lang_to_sents: dict[str, list[str]] = {}
    for lang in TARGET_LANGS:
        ds = load_dataset("openlanguagedata/flores_plus", lang, split=split)
        lang_to_sents[lang] = [row["text"] for row in ds]
    records = build_parallel_records(lang_to_sents, split=split, limit=limit)
    count = write_jsonl(out_path, records)
    print(f"Wrote {count} aligned FLORES+ records -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("datasets/parallel/flores_tier1_unlabeled.jsonl"))
    args = p.parse_args()
    fetch_from_hf(args.split, args.limit, args.out)


if __name__ == "__main__":
    main()
