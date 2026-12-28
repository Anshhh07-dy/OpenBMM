"""Format converters & Devanagari tokenizer for OpenBMM-NER.

Supports lossless conversion between:
- OpenBMM JSONL (`{"id", "lang", "source", "tokens", "ner_tags", "meta"}`)
- CoNLL-style 2-column BIO text
- Span JSONL (`{"id", "text", "entities": [{"start", "end", "label", "text"}]}`) compatible with NepLRL-NER
- INCEpTION-friendly TSV export
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


# Separate individual Devanagari danda/double-danda and standard ASCII/Unicode punctuation
_PUNCT_RE = re.compile(r"([।॥,.;:!?()\[\]{}\"'“”‘’—–\-/\\])")
_WS_RE = re.compile(r"\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def tokenize_devanagari(text: str) -> list[str]:
    """Whitespace + punctuation-separating tokenizer tailored to Devanagari prose."""
    spaced = _PUNCT_RE.sub(r" \1 ", text)
    return [tok for tok in _WS_RE.split(spaced.strip()) if tok]


def devanagari_char_ratio(text: str) -> float:
    """Fraction of non-whitespace characters in Devanagari Unicode block (U+0900..U+097F)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    deva = sum(1 for c in chars if _DEVANAGARI_RE.match(c))
    return deva / len(chars)


def bio_to_spans(tags: list[str], tokens: list[str] | None = None) -> list[dict]:
    """Convert BIO tags to strict half-open token spans [start, end).

    Illegal transitions (`O -> I-X` or `B-X -> I-Y`) start a new span conservatively
    so callers should also check `find_illegal_bio_transitions`.
    """
    spans: list[dict] = []
    cur_label: str | None = None
    cur_start: int | None = None

    def close(end_idx: int) -> None:
        nonlocal cur_label, cur_start
        if cur_label is not None and cur_start is not None:
            entry = {"start": cur_start, "end": end_idx, "label": cur_label}
            if tokens is not None:
                entry["text"] = " ".join(tokens[cur_start:end_idx])
            spans.append(entry)
        cur_label = None
        cur_start = None

    for i, tag in enumerate(tags):
        if tag == "O":
            close(i)
        elif tag.startswith("B-"):
            close(i)
            cur_label = tag[2:]
            cur_start = i
        elif tag.startswith("I-"):
            lbl = tag[2:]
            if cur_label == lbl:
                continue
            close(i)
            cur_label = lbl
            cur_start = i
        else:
            raise ValueError(f"Unrecognized BIO tag: {tag!r}")
    close(len(tags))
    return spans


def spans_to_bio(num_tokens: int, spans: list[dict]) -> list[str]:
    """Convert non-overlapping token spans [start, end) to BIO tags."""
    tags = ["O"] * num_tokens
    for sp in sorted(spans, key=lambda x: (x["start"], x["end"])):
        start, end, label = int(sp["start"]), int(sp["end"]), str(sp["label"])
        if not (0 <= start < end <= num_tokens):
            raise ValueError(f"Out-of-bounds span [{start}, {end}) for length {num_tokens}")
        for idx in range(start, end):
            if tags[idx] != "O":
                raise ValueError(f"Overlapping spans at token index {idx}")
            tags[idx] = f"B-{label}" if idx == start else f"I-{label}"
    return tags


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_conll(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(f"# id = {rec['id']}\n")
            for tok, tag in zip(rec["tokens"], rec["ner_tags"]):
                f.write(f"{tok}\t{tag}\n")
            f.write("\n")


def read_conll(path: Path, default_lang: str = "und") -> list[dict]:
    records: list[dict] = []
    tokens: list[str] = []
    tags: list[str] = []
    cur_id: str | None = None

    def flush() -> None:
        nonlocal tokens, tags, cur_id
        if tokens:
            records.append({
                "id": cur_id or f"{default_lang}_{len(records):06d}",
                "lang": default_lang,
                "tokens": tokens,
                "ner_tags": tags,
            })
        tokens, tags, cur_id = [], [], None

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                flush()
                continue
            if line.startswith("# id ="):
                cur_id = line.split("=", 1)[1].strip()
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed CoNLL line: {raw!r}")
            tokens.append(parts[0])
            tags.append(parts[-1])
    flush()
    return records


def to_span_jsonl_records(records: Iterable[dict]) -> list[dict]:
    out = []
    for rec in records:
        spans = bio_to_spans(rec["ner_tags"], rec["tokens"])
        out.append({
            "id": rec["id"],
            "lang": rec.get("lang", "und"),
            "text": " ".join(rec["tokens"]),
            "tokens": rec["tokens"],
            "entities": spans,
        })
    return out


def write_inception_tsv(path: Path, records: Iterable[dict]) -> None:
    """Export simplified WebAnno TSV 3.3 compatible annotation sheet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("#FORMAT=WebAnno TSV 3.3\n")
        f.write("#T_SP=webanno.custom.OpenBMMNER|label\n\n")
        for s_idx, rec in enumerate(records, start=1):
            text = " ".join(rec["tokens"])
            f.write(f"\n#Text={text}\n")
            spans = bio_to_spans(rec["ner_tags"]) if rec.get("ner_tags") else []
            tok_to_lbl: dict[int, str] = {}
            for sp_id, sp in enumerate(spans, start=1):
                for t_i in range(sp["start"], sp["end"]):
                    tok_to_lbl[t_i] = f"{sp['label']}[{sp_id}]"
            offset = 0
            for t_i, tok in enumerate(rec["tokens"]):
                start_c = offset
                end_c = offset + len(tok)
                lbl = tok_to_lbl.get(t_i, "_")
                f.write(f"{s_idx}-{t_i + 1}\t{start_c}-{end_c}\t{tok}\t{lbl}\n")
                offset = end_c + 1
