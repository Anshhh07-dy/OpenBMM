"""ASR inference runner for BMM-SpokenNER (Whisper & RESPIN E-Branchformer hook).

Updates manifest JSONL records in place (or to `--out`) by populating
`record["asr_transcripts"][model_tag]`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets.annotations.format_converters import read_jsonl, write_jsonl


def run_whisper(manifest: list[dict], model_size: str, lang_hint: str, model_tag: str) -> list[dict]:
    try:
        import whisper  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install `openai-whisper` (see requirements-gpu.txt) to run Whisper inference.") from exc

    model = whisper.load_model(model_size)
    out = []
    for rec in manifest:
        audio = rec.get("audio_path", "")
        if not audio or not Path(audio).exists():
            raise FileNotFoundError(f"Audio file missing for {rec.get('utt_id')}: {audio}")
        res = model.transcribe(audio, language=lang_hint, task="transcribe")
        rec = dict(rec)
        rec.setdefault("asr_transcripts", {})[model_tag] = res["text"].strip()
        out.append(rec)
    return out


def merge_external_asr_tsv(manifest: list[dict], tsv_path: Path, model_tag: str) -> list[dict]:
    """Attach externally decoded transcripts (e.g., IISc RESPIN E-Branchformer `utt_id\\ttext`)."""
    hyp_map: dict[str, str] = {}
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1) if "\t" in line else line.split(" ", 1)
            if len(parts) == 2:
                hyp_map[parts[0].strip()] = parts[1].strip()
    out = []
    for rec in manifest:
        rec = dict(rec)
        if rec["utt_id"] in hyp_map:
            rec.setdefault("asr_transcripts", {})[model_tag] = hyp_map[rec["utt_id"]]
        out.append(rec)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("whisper", "external_tsv"), required=True)
    p.add_argument("--model-tag", required=True)
    p.add_argument("--whisper-size", default="large-v3")
    p.add_argument("--whisper-lang", default="hi")
    p.add_argument("--external-tsv", type=Path, default=None)
    args = p.parse_args()

    recs = read_jsonl(args.manifest)
    if args.backend == "whisper":
        updated = run_whisper(recs, args.whisper_size, args.whisper_lang, args.model_tag)
    else:
        if args.external_tsv is None:
            raise ValueError("--external-tsv required for backend=external_tsv")
        updated = merge_external_asr_tsv(recs, args.external_tsv, args.model_tag)
    n = write_jsonl(args.out, updated)
    print(f"Updated {n} manifest records with ASR tag `{args.model_tag}` -> {args.out}")


if __name__ == "__main__":
    main()
