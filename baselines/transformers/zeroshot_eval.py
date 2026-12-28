"""Zero-shot Hindi tagger evaluation (e.g., cfilt/HiNER-Original-XLM-R-Large) on OpenBMM-NER."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annotation.schema.mapping_validator import project_bio_tags
from datasets.annotations.format_converters import read_jsonl
from evaluation.span_metrics.bio_constraints import repair_bio_sequence
from evaluation.span_metrics.scorers import evaluate_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf-model", default="cfilt/HiNER-Original-XLM-R-Large")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--project-to", choices=("conll_hiner_3", "clia_coarse"), default="conll_hiner_3")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline  # type: ignore

    tok = AutoTokenizer.from_pretrained(args.hf_model)
    mod = AutoModelForTokenClassification.from_pretrained(args.hf_model)
    nlp = pipeline("token-classification", model=mod, tokenizer=tok, aggregation_strategy="simple")

    records = read_jsonl(args.input)
    golds, preds = [], []
    for r in records:
        text = " ".join(r["tokens"])
        ents = nlp(text)
        # Map character spans back onto OpenBMM whitespace tokens
        offsets = []
        pos = 0
        for w in r["tokens"]:
            offsets.append((pos, pos + len(w)))
            pos += len(w) + 1
        pred_tags = ["O"] * len(r["tokens"])
        for e in ents:
            lbl = e["entity_group"]
            if lbl not in ("PER", "LOC", "ORG"):
                continue
            first = True
            for ti, (s, en) in enumerate(offsets):
                if max(s, e["start"]) < min(en, e["end"]):
                    pred_tags[ti] = f"{'B' if first else 'I'}-{lbl}"
                    first = False
        preds.append(repair_bio_sequence(pred_tags))
        golds.append(project_bio_tags(r["ner_tags"], target=args.project_to))

    report = evaluate_all(golds, preds)
    report["hf_model"] = args.hf_model
    report["projected_to"] = args.project_to
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
