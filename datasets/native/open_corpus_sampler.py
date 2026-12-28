"""Tier 2 Native Open-Corpus Sampler (HPLT v3.0 CC0, Wikipedia CC BY-SA 4.0).

Every sampled sentence retains full per-record provenance:
  - `source` ("HPLT-v3.0" vs. "Wikipedia")
  - `dataset_id` (e.g., "hplt-v3.0/bho_Deva/samples.json" or "bhwiki")
  - `source_url` (HPLT sample endpoint or exact Wikipedia oldid permalink)
  - `source_title` (article title or HPLT bucket/doc index)
  - `quality_bucket` (integer HPLT quality score 5..10, or None for Wikipedia)
  - `retrieved_at` (UTC ISO date)
  - `license` ("CC0-1.0" or "CC-BY-SA-4.0" — kept strictly separate)
  - `language_verification_status` ("unverified_upstream_lid")
  - `deva_char_ratio`, `blind_gold_required`, `preseeded`

Never mixes Project Varanasi (CC BY-NC-SA 4.0) or WikiANN (unknown license).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from datasets.annotations.format_converters import devanagari_char_ratio, tokenize_devanagari, write_jsonl

WIKI_DOMAINS = {
    "bho_Deva": ("bh.wikipedia.org", "bhwiki"),
    "mai_Deva": ("mai.wikipedia.org", "maiwiki"),
    "mag_Deva": ("mag.wikipedia.org", "magwiki"),
}

HPLT_V3_SAMPLES = {
    "bho_Deva": "https://data.hplt-project.org/three/sorted/bho_Deva.json",
    "mai_Deva": "https://data.hplt-project.org/three/sorted/mai_Deva.json",
    "mag_Deva": "https://data.hplt-project.org/three/sorted/mag_Deva.json",
}

_SENT_SPLIT_RE = re.compile(r"(?<=[।॥?!])\s+|\n+")
_BOILERPLATE_RE = re.compile(
    r"(https?://|www\.|\.com\b|\.in\b|\.org\b|comments?\b|copyright|\.{4,}|={2,}|^[*#•\-|]+)",
    re.I,
)
_HEADING_RE = re.compile(r"^\s*==+.*==+\s*$")


def _clean_sentence(seg: str) -> str:
    return re.sub(r"\s+", " ", seg).strip()


def _is_noisy(sent: str) -> bool:
    if _HEADING_RE.match(sent) or _BOILERPLATE_RE.search(sent):
        return True
    # Reject sentences dominated by ellipses, ASCII symbols, or repeated punctuation
    if sent.count("।") > 2 or sent.count("|") >= 1 or sent.count("...") >= 2:
        return True
    return False


def filter_and_dedup_docs(
    docs: Iterable[dict[str, Any]],
    lang: str,
    source: str,
    license_id: str,
    min_tokens: int = 6,
    max_tokens: int = 40,
    min_deva_ratio: float = 0.85,
    max_sentences: int = 2000,
    max_per_doc: int | None = None,
    seed: int = 42,
    global_seen: set[str] | None = None,
    blind_gold_required: bool = False,
) -> list[dict[str, Any]]:
    """Sample, filter, deduplicate, and provenance-tag sentences from structured document dicts."""
    seen = global_seen if global_seen is not None else set()
    rng = random.Random(seed)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    source_slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
    kept: list[dict[str, Any]] = []

    for doc in docs:
        text = str(doc.get("text", ""))
        raw_segs = [_clean_sentence(s) for s in _SENT_SPLIT_RE.split(text)]
        candidates: list[tuple[str, list[str], float, str]] = []
        local_seen: set[str] = set()
        for sent in raw_segs:
            if not sent or _is_noisy(sent):
                continue
            ratio = devanagari_char_ratio(sent)
            if ratio < min_deva_ratio:
                continue
            tokens = tokenize_devanagari(sent)
            if not (min_tokens <= len(tokens) <= max_tokens):
                continue
            # Require at least one sentence-ending or lexical diversity cue (avoid tiny fragments)
            if len(set(tokens)) < max(4, int(0.55 * len(tokens))):
                continue
            norm_hash = hashlib.sha1(sent.encode("utf-8")).hexdigest()[:16]
            if norm_hash in seen or norm_hash in local_seen:
                continue
            local_seen.add(norm_hash)
            candidates.append((sent, tokens, ratio, norm_hash))

        if max_per_doc is not None and len(candidates) > max_per_doc:
            rng.shuffle(candidates)
            candidates = candidates[:max_per_doc]

        for sent, tokens, ratio, norm_hash in candidates:
            seen.add(norm_hash)
            kept.append({
                "id": f"{lang}_{source_slug}_{norm_hash}",
                "lang": lang,
                "source": source,
                "dataset_id": doc.get("dataset_id", source),
                "source_url": doc.get("source_url", ""),
                "source_title": doc.get("source_title", ""),
                "quality_bucket": doc.get("quality_bucket"),
                "retrieved_at": retrieved_at,
                "license": license_id,
                "redistribution_note": doc.get("redistribution_note", ""),
                "deva_char_ratio": round(ratio, 4),
                "language_verification_status": "unverified_upstream_lid",
                "blind_gold_required": blind_gold_required,
                "preseeded": False,
                "text": sent,
                "tokens": tokens,
                "ner_tags": ["O"] * len(tokens),
            })
            if len(kept) >= max_sentences:
                return kept
    return kept


def filter_and_dedup(
    raw_texts: Iterable[str],
    lang: str,
    source: str,
    license_id: str,
    min_tokens: int = 5,
    max_tokens: int = 45,
    min_deva_ratio: float = 0.80,
    max_sentences: int = 2000,
) -> list[dict[str, Any]]:
    """Backwards-compatible convenience wrapper for plain string iterables."""
    docs = [{"text": t, "dataset_id": source} for t in raw_texts]
    return filter_and_dedup_docs(
        docs,
        lang=lang,
        source=source,
        license_id=license_id,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        min_deva_ratio=min_deva_ratio,
        max_sentences=max_sentences,
    )


def fetch_wikipedia_docs(
    lang: str,
    n_articles: int = 80,
    user_agent: str = "OpenBMM-Sampler/1.0 (https://github.com/openbmm; academic research)",
) -> list[dict[str, Any]]:
    """Fetch random mainspace Wikipedia articles with exact oldid permalink provenance."""
    domain, wiki_id = WIKI_DOMAINS[lang]
    docs: list[dict[str, Any]] = []
    seen_pageids: set[int] = set()
    attempts = 0
    while len(docs) < n_articles and attempts < 40:
        attempts += 1
        batch = min(20, max(5, n_articles - len(docs)))
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "random",
            "grnnamespace": 0,
            "grnlimit": batch,
            "prop": "extracts|info",
            "explaintext": 1,
            "inprop": "url",
            "format": "json",
        })
        url = f"https://{domain}/w/api.php?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=20) as r:
            payload = json.loads(r.read().decode("utf-8"))
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            pid = int(page.get("pageid", 0))
            if not pid or pid in seen_pageids:
                continue
            extract = str(page.get("extract", "")).strip()
            if len(extract) < 80:
                continue
            seen_pageids.add(pid)
            revid = page.get("lastrevid")
            title = str(page.get("title", ""))
            permalink = (
                f"https://{domain}/?curid={pid}&oldid={revid}"
                if revid
                else str(page.get("fullurl", f"https://{domain}/?curid={pid}"))
            )
            docs.append({
                "text": extract,
                "dataset_id": f"wikimedia/{wiki_id}",
                "source_url": permalink,
                "source_title": title,
                "quality_bucket": None,
                "redistribution_note": "Upstream CC BY-SA 4.0 (Wikimedia ShareAlike + attribution required).",
            })
    return docs


def fetch_hplt_v3_sample_docs(
    lang: str,
    min_quality: int = 5,
    user_agent: str = "OpenBMM-Sampler/1.0 (academic research)",
) -> list[dict[str, Any]]:
    """Download HPLT v3.0 preview sample JSON with quality-bucket document provenance."""
    url = HPLT_V3_SAMPLES[lang]
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode("utf-8"))
    docs: list[dict[str, Any]] = []
    samples = data.get("samples", data) if isinstance(data, dict) else data
    if isinstance(samples, dict):
        keys = sorted(samples.keys(), key=lambda k: int(k) if str(k).isdigit() else -1, reverse=True)
        for k in keys:
            q = int(k) if str(k).isdigit() else None
            if q is not None and q < min_quality:
                continue
            vals = samples[k]
            if isinstance(vals, list):
                for d_idx, item in enumerate(vals):
                    txt = item if isinstance(item, str) else (item.get("text", "") if isinstance(item, dict) else "")
                    if not txt or not txt.strip():
                        continue
                    docs.append({
                        "text": str(txt),
                        "dataset_id": f"hplt-v3.0/{lang}/samples.json",
                        "source_url": url,
                        "source_title": f"hplt_v3_{lang}_q{k}_doc{d_idx}",
                        "quality_bucket": q,
                        "redistribution_note": "Upstream CC0 1.0 (Public Domain Dedication; verify individual web-text excerpts for residual rights before public corpus redistribution).",
                    })
    return docs


def fetch_wikipedia_extracts(lang: str, n_articles: int = 50, user_agent: str = "OpenBMM-Sampler/1.0") -> list[str]:
    return [d["text"] for d in fetch_wikipedia_docs(lang, n_articles=n_articles, user_agent=user_agent)]


def fetch_hplt_v3_sample_json(lang: str, min_quality: int = 5, user_agent: str = "OpenBMM-Sampler/1.0") -> list[str]:
    return [d["text"] for d in fetch_hplt_v3_sample_docs(lang, min_quality=min_quality, user_agent=user_agent)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lang", required=True, choices=tuple(WIKI_DOMAINS.keys()))
    p.add_argument("--source", default="wikipedia", choices=("wikipedia", "hplt_sample"))
    p.add_argument("--articles", type=int, default=40)
    p.add_argument("--max-sentences", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.source == "wikipedia":
        docs = fetch_wikipedia_docs(args.lang, n_articles=args.articles)
        lic = "CC-BY-SA-4.0"
        src_name = "Wikipedia"
    else:
        docs = fetch_hplt_v3_sample_docs(args.lang)
        lic = "CC0-1.0"
        src_name = "HPLT-v3.0"

    recs = filter_and_dedup_docs(docs, lang=args.lang, source=src_name, license_id=lic, max_sentences=args.max_sentences)
    n = write_jsonl(args.out, recs)
    print(f"Sampled {n} provenance-tagged Devanagari sentences ({lic}) -> {args.out}")


if __name__ == "__main__":
    main()
