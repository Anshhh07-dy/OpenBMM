"""Language-Adaptive Pretraining (LAPT) via continual MLM over open BMM corpora (HPLT v3.0 CC0)."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True, help="e.g. google/muril-base-cased or xlm-roberta-base")
    p.add_argument("--corpus-txt", type=Path, required=True, help="Plain UTF-8 Devanagari text, one sentence per line")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--mlm-prob", type=float, default=0.15)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model)
    raw = load_dataset("text", data_files={"train": str(args.corpus_txt)})

    def tok(ex):
        return tokenizer(ex["text"], truncation=True, max_length=args.block_size)

    ds = raw.map(tok, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=args.mlm_prob)
    train_args = TrainingArguments(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        save_strategy="epoch",
        seed=args.seed,
        fp16=False,
        bf16=True,
        logging_steps=100,
    )
    Trainer(model=model, args=train_args, train_dataset=ds["train"], data_collator=collator).train()
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"Saved LAPT checkpoint -> {args.out_dir}")


if __name__ == "__main__":
    main()
