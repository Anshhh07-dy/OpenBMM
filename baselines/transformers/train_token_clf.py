"""Unified multilingual transformer NER trainer (mBERT, XLM-R, MuRIL, IndicBERTv2, Glot500-m).

Features:
- Multi-seed runs (`--seeds 42 43 44 45 46`) outputting mean ± std and per-seed predictions
- Optional constrained vs. unconstrained BIO Viterbi decoding over emission logits
- Few-shot sampling (`--max-train-samples K`)
- Strict word-level evaluation via first-subword alignment (using `evaluation.span_metrics.scorers`)
Requires GPU stack (`pip install -r requirements-gpu.txt`).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from annotation.schema.mapping_validator import bio_tagset, load_schema
from datasets.annotations.format_converters import read_jsonl
from evaluation.significance.stats import summarize_seeds
from evaluation.span_metrics.bio_constraints import constrained_viterbi_decode
from evaluation.span_metrics.scorers import evaluate_all


def align_first_subword_labels(word_ids: list[int | None], tags: list[str], label2id: dict[str, int]) -> list[int]:
    aligned: list[int] = []
    prev_w: int | None = None
    for wid in word_ids:
        if wid is None:
            aligned.append(-100)
        elif wid != prev_w:
            aligned.append(label2id[tags[wid]])
        else:
            aligned.append(-100)
        prev_w = wid
    return aligned


def decode_word_predictions(
    logits: np.ndarray,
    word_ids: list[int | None],
    num_words: int,
    id2label: list[str],
    constrained_bio: bool = True,
) -> list[str]:
    word_logits: list[np.ndarray] = []
    seen: set[int] = set()
    for pos, wid in enumerate(word_ids):
        if wid is not None and wid not in seen and wid < num_words:
            seen.add(wid)
            word_logits.append(logits[pos])
    while len(word_logits) < num_words:
        vec = np.zeros(len(id2label), dtype=np.float32)
        vec[id2label.index("O")] = 1.0
        word_logits.append(vec)
    em = np.stack(word_logits[:num_words], axis=0)
    if constrained_bio:
        return constrained_viterbi_decode(em, id2label, transitions=None, constrained=True)
    return [id2label[int(i)] for i in np.argmax(em, axis=-1)]


def run_single_seed(args: argparse.Namespace, seed: int, id2label: list[str], out_dir: Path) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label2id = {l: i for i, l in enumerate(id2label)}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=len(id2label),
        id2label={i: l for i, l in enumerate(id2label)},
        label2id=label2id,
    ).to(device)

    train_recs = read_jsonl(args.train)
    if args.max_train_samples and len(train_recs) > args.max_train_samples:
        rng = random.Random(seed)
        rng.shuffle(train_recs)
        train_recs = train_recs[: args.max_train_samples]
    dev_recs = read_jsonl(args.dev)
    test_recs = read_jsonl(args.test)

    def encode(recs: list[dict]) -> list[dict]:
        enc = []
        for r in recs:
            tok = tokenizer(r["tokens"], is_split_into_words=True, truncation=True, max_length=args.max_length)
            wids = tok.word_ids()
            tok["labels"] = align_first_subword_labels(wids, r["ner_tags"], label2id)
            tok["word_ids"] = wids
            tok["num_words"] = len(r["tokens"])
            tok["gold_tags"] = r["ner_tags"]
            enc.append(tok)
        return enc

    def collate(batch: list[dict]):
        max_l = max(len(b["input_ids"]) for b in batch)
        pad_id = tokenizer.pad_token_id or 0
        input_ids, attn_mask, labels = [], [], []
        for b in batch:
            pad = max_l - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            attn_mask.append(b["attention_mask"] + [0] * pad)
            labels.append(b["labels"] + [-100] * pad)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            batch,
        )

    tr_loader = DataLoader(encode(train_recs), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dv_data = encode(dev_recs)
    te_data = encode(test_recs)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(tr_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    @torch.no_grad()
    def eval_split(enc_data: list[dict], constrained: bool) -> tuple[list[list[str]], dict]:
        model.eval()
        preds, golds = [], []
        for start in range(0, len(enc_data), args.batch_size):
            ids, mask, _, batch = collate(enc_data[start : start + args.batch_size])
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.cpu().numpy()
            for row_logits, b in zip(logits, batch):
                preds.append(decode_word_predictions(row_logits, b["word_ids"], b["num_words"], id2label, constrained))
                golds.append(b["gold_tags"])
        return preds, evaluate_all(golds, preds)

    best_dev = -1.0
    best_state = None
    for _ in range(args.epochs):
        model.train()
        for ids, mask, lbls, _ in tr_loader:
            opt.zero_grad()
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lbls.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        _, dev_rep = eval_split(dv_data, constrained=True)
        if dev_rep["strict_span"]["micro_f1"] >= best_dev:
            best_dev = dev_rep["strict_span"]["micro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    preds_con, rep_con = eval_split(te_data, constrained=True)
    _, rep_unc = eval_split(te_data, constrained=False)
    seed_out = out_dir / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    (seed_out / "predictions_constrained.json").write_text(json.dumps(preds_con, ensure_ascii=False) + "\n", encoding="utf-8")
    result = {
        "seed": seed,
        "best_dev_micro_f1": best_dev,
        "test_constrained": rep_con,
        "test_unconstrained": rep_unc,
    }
    (seed_out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name-or-path", required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = p.parse_args()

    schema = load_schema()
    id2label = bio_tagset([c["label"] for c in schema["core_classes"]])
    runs = [run_single_seed(args, s, id2label, args.out_dir) for s in args.seeds]

    summary = {
        "model": args.model_name_or_path,
        "constrained_micro_f1": summarize_seeds([r["test_constrained"]["strict_span"]["micro_f1"] for r in runs]),
        "constrained_macro_f1": summarize_seeds([r["test_constrained"]["entity_macro"]["macro_f1_all"] for r in runs]),
        "unconstrained_micro_f1": summarize_seeds([r["test_unconstrained"]["strict_span"]["micro_f1"] for r in runs]),
        "unconstrained_illegal_bio": summarize_seeds([float(r["test_unconstrained"]["strict_span"]["illegal_bio_transitions"]) for r in runs]),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
