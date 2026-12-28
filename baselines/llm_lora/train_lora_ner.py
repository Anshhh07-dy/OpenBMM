"""Parameter-efficient LLM + LoRA structured NER trainer/evaluator (PEFT + TRL-free).

Formats each sentence into a strict JSON extraction prompt returning:
  [{"text": "...", "label": "PER|LOC|ORG|FAC|DAT|NUM|CUL|BIO"}]
and projects predicted spans cleanly back onto BIO tags for identical strict-span scoring.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets.annotations.format_converters import bio_to_spans, read_jsonl
from evaluation.span_metrics.scorers import evaluate_all

PROMPT_TEMPLATE = (
    "Extract all named entities from the following Devanagari sentence. "
    "Use ONLY labels: PER, LOC, ORG, FAC, DAT, NUM, CUL, BIO. "
    "Return a valid JSON array of objects with keys \"text\" and \"label\".\n\n"
    "Sentence: {sentence}\nJSON:"
)


def spans_json_to_bio(tokens: list[str], pred_json: str) -> tuple[list[str], bool]:
    """Align JSON entity predictions back to token BIO tags; returns (tags, parse_ok)."""
    m = re.search(r"\[.*\]", pred_json, re.S)
    if not m:
        return ["O"] * len(tokens), False
    try:
        items = json.loads(m.group(0))
        if not isinstance(items, list):
            return ["O"] * len(tokens), False
    except json.JSONDecodeError:
        return ["O"] * len(tokens), False

    tags = ["O"] * len(tokens)
    for item in items:
        if not isinstance(item, dict):
            continue
        ent_toks = str(item.get("text", "")).split()
        lbl = str(item.get("label", "")).strip()
        if not ent_toks or lbl not in {"PER", "LOC", "ORG", "FAC", "DAT", "NUM", "CUL", "BIO"}:
            continue
        for i in range(len(tokens) - len(ent_toks) + 1):
            if tokens[i : i + len(ent_toks)] == ent_toks and all(t == "O" for t in tags[i : i + len(ent_toks)]):
                tags[i] = f"B-{lbl}"
                for j in range(1, len(ent_toks)):
                    tags[i + j] = f"I-{lbl}"
                break
    return tags, True


def format_training_pair(rec: dict) -> tuple[str, str]:
    prompt = PROMPT_TEMPLATE.format(sentence=" ".join(rec["tokens"]))
    gold = [{"text": s["text"], "label": s["label"]} for s in bio_to_spans(rec["ner_tags"], rec["tokens"])]
    return prompt, json.dumps(gold, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer  # type: ignore

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)

    train_recs = read_jsonl(args.train)
    ds = []
    for r in train_recs:
        pr, ans = format_training_pair(r)
        full = pr + " " + ans + tokenizer.eos_token
        ids = tokenizer(full, truncation=True, max_length=512)["input_ids"]
        ds.append({"input_ids": ids, "labels": list(ids)})

    def collate(batch):
        mx = max(len(x["input_ids"]) for x in batch)
        pid = tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([x["input_ids"] + [pid] * (mx - len(x["input_ids"])) for x in batch]),
            "labels": torch.tensor([x["labels"] + [-100] * (mx - len(x["labels"])) for x in batch]),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(args.out_dir), num_train_epochs=args.epochs, learning_rate=args.lr, per_device_train_batch_size=4, bf16=True, save_strategy="epoch", seed=args.seed),
        train_dataset=ds,
        data_collator=collate,
    ).train()

    # Evaluate
    model.eval()
    test_recs = read_jsonl(args.test)
    golds, preds, bad = [], [], 0
    for r in test_recs:
        pr = PROMPT_TEMPLATE.format(sentence=" ".join(r["tokens"]))
        inp = tokenizer(pr, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=192, do_sample=False)
        out_txt = tokenizer.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
        bio, ok = spans_json_to_bio(r["tokens"], out_txt)
        if not ok:
            bad += 1
        preds.append(bio)
        golds.append(r["ner_tags"])

    rep = evaluate_all(golds, preds)
    rep["json_parse_failures"] = bad
    (args.out_dir / "metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
