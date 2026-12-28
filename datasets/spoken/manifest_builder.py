"""Spoken NER manifest builder for RESPIN-S1.0 and VAANI (CC BY 4.0).

Builds pointer manifests preserving official speaker/dialect/domain splits without
re-hosting upstream audio. Each record tracks:
  utt_id, lang, dialect, domain, split, audio_path, gold_transcript, asr_transcripts
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from datasets.annotations.format_converters import tokenize_devanagari, write_jsonl


def build_respin_manifest(tsv_or_csv: Path, lang: str, split: str, out_path: Path) -> int:
    """Parse generic RESPIN-S1.0 metadata table (columns: utt_id, audio_path, text[, dialect, domain, speaker_id])."""
    delimiter = "\t" if tsv_or_csv.suffix.lower() in (".tsv", ".txt") else ","
    records: list[dict] = []
    with tsv_or_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            text = (row.get("text") or row.get("transcript") or "").strip()
            if not text:
                continue
            tokens = tokenize_devanagari(text)
            records.append({
                "utt_id": row.get("utt_id") or row.get("id"),
                "lang": lang,
                "source": "RESPIN-S1.0",
                "license": "CC-BY-4.0",
                "split": split,
                "dialect": row.get("dialect", "unknown"),
                "domain": row.get("domain", "agri_finance"),
                "speaker_id": row.get("speaker_id", "unknown"),
                "audio_path": row.get("audio_path") or row.get("wav_path", ""),
                "gold_transcript": text,
                "tokens": tokens,
                "ner_tags": ["O"] * len(tokens),
                "asr_transcripts": {},
            })
    return write_jsonl(out_path, records)


def validate_manifest(path: Path) -> dict:
    total = 0
    speakers: set[str] = set()
    dialects: set[str] = set()
    missing_audio = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            total += 1
            speakers.add(str(rec.get("speaker_id", "unknown")))
            dialects.add(str(rec.get("dialect", "unknown")))
            if not rec.get("audio_path"):
                missing_audio += 1
    return {
        "utterances": total,
        "unique_speakers": len(speakers),
        "dialects": sorted(dialects),
        "missing_audio_paths": missing_audio,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--lang", required=True, choices=("bho_Deva", "mai_Deva", "mag_Deva"))
    p.add_argument("--split", required=True, choices=("train", "dev", "test"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    n = build_respin_manifest(args.input, args.lang, args.split, args.out)
    print(f"Wrote {n} spoken manifest rows -> {args.out}")
    print(json.dumps(validate_manifest(args.out), indent=2))


if __name__ == "__main__":
    main()
