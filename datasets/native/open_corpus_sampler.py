"""Tier 2 Native Open-Corpus Sampler (HPLT v3.0 CC0, Wikipedia CC BY-SA 4.0, FineWeb-2 ODC-BY).

Applies:
- Sentence splitting on Devanagari danda (।/॥) and line boundaries
- Length bounds (5..45 tokens)
- Devanagari script-purity threshold (>= 0.80) to drop template/HTML/English noise
- Exact normalized deduplication via SHA-1
- Source license tagging per record (never mixes Project Varanasi CC BY-NC-SA 4.0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

from datasets.annotations.format_converters import devanagari_char_ratio, tokenize_devanagari, write_jsonl

WIKI_DOMAINS = {
    "bho_Deva": "bh.wikipedia.org",
    "mai_Deva": "mai.wikipedia.org",
    "mag_Deva": "mag.wikipedia.org",
}

HPLT_V3_SAMPLES = {
    "bho_Deva": "https://data.hplt-project.org/three/sorted/bho_Deva.json",
    "mai_Deva": "https://data.hplt-project.org/three/sorted/mai_Deva.json",
    "mag_Deva": "https://data.hplt-project.org/three/sorted/mag_Deva.json",
}

_SENT_SPLIT_RE = re.compile(r"(?<=[।॥?!])\s+|\n+")


def filter_and_dedup(
    raw_texts: Iterable[str],
    lang: str,
    source: str,
    license_id: str,
    min_tokens: int = 5,
    max_tokens: int = 45,
    min_deva_ratio: float = 0.80,
    max_sentences: int = 2000,
) -> list[dict]:
    seen: set[str] = set()
    kept: list[dict] = []
    for doc in raw_texts:
        for seg in _SENT_SPLIT_RE.split(doc):
            sent = re.sub(r"\s+", " ", seg).strip()
            if not sent or devanagari_char_ratio(sent) < min_deva_ratio:
                continue
            tokens = tokenize_devanagari(sent)
            if not (min_tokens <= len(tokens) <= max_tokens):
                continue
            norm_hash = hashlib.sha1(sent.encode("utf-8")).hexdigest()[:16]
            if norm_hash in seen:
                continue
            seen.add(norm_hash)
            kept.append({
                "id": f"{lang}_{source}_{norm_hash}",
                "lang": lang,
                "source": source,
                "license": license_id,
                "text": sent,
                "tokens": tokens,
                "ner_tags": ["O"] * len(tokens),
                "blind_gold_required": False,
            })
            if len(kept) >= max_sentences:
                return kept
    return kept


def fetch_wikipedia_extracts(lang: str, n_articles: int = 50, user_agent: str = "OpenBMM-Sampler/1.0") -> list[str]:
    domain = WIKI_DOMAINS[lang]
    texts: list[str] = []
    remaining = n_articles
    while remaining > 0:
        batch = min(remaining, 20)
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "random",
            "grnnamespace": 0,
            "grnlimit": batch,
            "prop": "extracts",
            "explaintext": 1,
            "format": "json",
        })
        url = f"https://{domain}/w/api.php?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=15) as r:
            payload = json.loads(r.read().decode("utf-8"))
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "").strip()
            if extract:
                texts.append(extract)
        remaining -= batch
    return texts


def fetch_hplt_v3_sample_json(lang: str, min_quality: int = 5, user_agent: str = "OpenBMM-Sampler/1.0") -> list[str]:
    """Download lightweight HPLT v3.0 preview sample JSON (quality-bucket dict schema)."""
    url = HPLT_V3_SAMPLES[lang]
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    out: list[str] = []
    samples = data.get("samples", data) if isinstance(data, dict) else data
    if isinstance(samples, dict):
        # Iterate highest quality buckets first (e.g., "10", "9", ..., "5")
        keys = sorted(samples.keys(), key=lambda k: int(k) if str(k).isdigit() else -1, reverse=True)
        for k in keys:
            if str(k).isdigit() and int(k) < min_quality:
                continue
            vals = samples[k]
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item.strip():
                        out.append(item)
                    elif isinstance(item, dict) and item.get("text"):
                        out.append(str(item["text"]))
    elif isinstance(samples, list):
        for item in samples:
            if isinstance(item, dict) and item.get("text"):
                out.append(str(item["text"]))
            elif isinstance(item, str):
                out.append(item)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lang", required=True, choices=tuple(WIKI_DOMAINS.keys()))
    p.add_argument("--source", default="wikipedia", choices=("wikipedia", "hplt_sample"))
    p.add_argument("--articles", type=int, default=40)
    p.add_argument("--max-sentences", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.source == "wikipedia":
        raw = fetch_wikipedia_extracts(args.lang, n_articles=args.articles)
        lic = "CC-BY-SA-4.0"
        src_name = f"wikipedia_{args.lang}"
    else:
        raw = fetch_hplt_v3_sample_json(args.lang)
        lic = "CC0-1.0"
        src_name = f"hplt_v3_{args.lang}"

    recs = filter_and_dedup(raw, lang=args.lang, source=src_name, license_id=lic, max_sentences=args.max_sentences)
    n = write_jsonl(args.out, recs)
    print(f"Sampled {n} deduplicated Devanagari sentences ({lic}) -> {args.out}")


if __name__ == "__main__":
    main()
