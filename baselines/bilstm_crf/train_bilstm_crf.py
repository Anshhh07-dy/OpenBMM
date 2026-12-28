"""Historical Neural Baseline: Ma & Hovy (2016) LSTM-CNNs-CRF in PyTorch.

Reproduces Mundotiya et al. (arXiv:2009.06451v1) §5.2 & Table 5 hyperparameters:
  - Bhojpuri: word_emb=100, char_emb=20, char_hidden=25
  - Maithili: word_emb=200, char_emb=20, char_hidden=50
  - Magahi:   word_emb=100, char_emb=30, char_hidden=50
  - Common:   4 char conv filter banks, BiLSTM word_hidden=200, batch=20, epochs=20,
              SGD(lr=0.015, decay=0.05/epoch), dropout=0.5, weight_decay=1e-8.

Extension: `--pretrained-vectors` accepts a fastText/word2vec text file to isolate
how much of the 2020 neural drop came from random initialization under 22%-28% OOV.
Requires GPU/PyTorch (`pip install -r requirements-gpu.txt`).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets.annotations.format_converters import read_jsonl
from evaluation.span_metrics.bio_constraints import build_bio_transition_mask
from evaluation.span_metrics.scorers import evaluate_all

LANG_PRESETS = {
    "bho": {"word_emb": 100, "char_emb": 20, "char_hidden": 25},
    "mai": {"word_emb": 200, "char_emb": 20, "char_hidden": 50},
    "mag": {"word_emb": 100, "char_emb": 30, "char_hidden": 50},
}


def build_model(
    vocab_size: int,
    char_vocab_size: int,
    num_tags: int,
    id2label: list[str],
    word_emb: int = 100,
    char_emb: int = 20,
    char_hidden: int = 25,
    word_hidden: int = 200,
    dropout: float = 0.5,
    constrained_bio: bool = True,
):
    import torch
    import torch.nn as nn

    class LinearChainCRF(nn.Module):
        def __init__(self, n_tags: int) -> None:
            super().__init__()
            self.n_tags = n_tags
            self.transitions = nn.Parameter(torch.empty(n_tags, n_tags))
            self.start_transitions = nn.Parameter(torch.empty(n_tags))
            nn.init.uniform_(self.transitions, -0.1, 0.1)
            nn.init.uniform_(self.start_transitions, -0.1, 0.1)
            if constrained_bio:
                a_start, a_trans = build_bio_transition_mask(id2label)
                self.register_buffer("start_mask", torch.tensor(a_start, dtype=torch.bool))
                self.register_buffer("trans_mask", torch.tensor(a_trans, dtype=torch.bool))
            else:
                self.register_buffer("start_mask", torch.ones(n_tags, dtype=torch.bool))
                self.register_buffer("trans_mask", torch.ones(n_tags, n_tags, dtype=torch.bool))

        def _masked_params(self):
            s = self.start_transitions.masked_fill(~self.start_mask, -1e4)
            t = self.transitions.masked_fill(~self.trans_mask, -1e4)
            return s, t

        def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            start_t, trans_t = self._masked_params()
            bsz, seq_len, _ = emissions.shape
            # Gold score
            gold = start_t[tags[:, 0]] + emissions[torch.arange(bsz, device=emissions.device), 0, tags[:, 0]]
            for step in range(1, seq_len):
                m = mask[:, step]
                step_score = trans_t[tags[:, step - 1], tags[:, step]] + emissions[:, step].gather(1, tags[:, step : step + 1]).squeeze(1)
                gold = gold + step_score * m
            # Partition score (log-sum-exp forward)
            alpha = start_t.unsqueeze(0) + emissions[:, 0]
            for step in range(1, seq_len):
                m = mask[:, step].unsqueeze(1)
                scores = alpha.unsqueeze(2) + trans_t.unsqueeze(0) + emissions[:, step].unsqueeze(1)
                next_alpha = torch.logsumexp(scores, dim=1)
                alpha = torch.where(m, next_alpha, alpha)
            log_z = torch.logsumexp(alpha, dim=1)
            return (log_z - gold).mean()

        @torch.no_grad()
        def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
            start_t, trans_t = self._masked_params()
            bsz, seq_len, _ = emissions.shape
            dp = start_t.unsqueeze(0) + emissions[:, 0]
            backptrs: list[torch.Tensor] = []
            for step in range(1, seq_len):
                scores = dp.unsqueeze(2) + trans_t.unsqueeze(0)
                best_scores, best_idx = scores.max(dim=1)
                next_dp = best_scores + emissions[:, step]
                m = mask[:, step].unsqueeze(1)
                dp = torch.where(m, next_dp, dp)
                backptrs.append(best_idx)
            paths: list[list[int]] = []
            lengths = mask.long().sum(dim=1).tolist()
            for b in range(bsz):
                L = int(lengths[b])
                best_last = int(dp[b].argmax().item())
                seq = [best_last]
                for step in range(L - 2, -1, -1):
                    seq.append(int(backptrs[step][b, seq[-1]].item()))
                seq.reverse()
                paths.append(seq)
            return paths

    class LSTMCNNsCRF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.word_embed = nn.Embedding(vocab_size, word_emb, padding_idx=0)
            self.char_embed = nn.Embedding(char_vocab_size, char_emb, padding_idx=0)
            # 4 character CNN filter layers (kernel sizes 2, 3, 4, 5)
            self.convs = nn.ModuleList([
                nn.Conv1d(char_emb, char_hidden, kernel_size=k, padding=k // 2) for k in (2, 3, 4, 5)
            ])
            self.char_proj = nn.Linear(char_hidden * 4, char_hidden)
            self.dropout = nn.Dropout(dropout)
            self.bilstm = nn.LSTM(
                word_emb + char_hidden,
                word_hidden // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.classifier = nn.Linear(word_hidden, num_tags)
            self.crf = LinearChainCRF(num_tags)

        def emissions(self, word_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, max_c = char_ids.shape
            c = self.char_embed(char_ids.view(bsz * seq_len, max_c)).transpose(1, 2)
            pooled = [torch.relu(conv(c)).max(dim=2).values for conv in self.convs]
            c_rep = self.char_proj(torch.cat(pooled, dim=1)).view(bsz, seq_len, -1)
            w_rep = self.word_embed(word_ids)
            x = self.dropout(torch.cat([w_rep, c_rep], dim=-1))
            h, _ = self.bilstm(x)
            return self.classifier(self.dropout(h))

    return LSTMCNNsCRF()


def _load_pretrained_word_vectors(path: Path, word2id: dict[str, int], dim: int):
    import numpy as np

    mat = np.random.normal(0.0, 0.1, size=(len(word2id), dim)).astype("float32")
    mat[0] = 0.0
    hits = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().split()
        if len(first) == dim + 1 and first[0] in word2id:
            mat[word2id[first[0]]] = [float(x) for x in first[1:]]
            hits += 1
        for line in f:
            parts = line.rstrip().split()
            if len(parts) != dim + 1:
                continue
            w = parts[0]
            if w in word2id:
                mat[word2id[w]] = [float(x) for x in parts[1:]]
                hits += 1
    return mat, hits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--lang-preset", choices=("bho", "mai", "mag"), default="bho")
    p.add_argument("--pretrained-vectors", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.015)
    p.add_argument("--lr-decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--weight-decay", type=float, default=1e-8)
    p.add_argument("--unconstrained-bio", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to train LSTM-CNNs-CRF (see requirements-gpu.txt).") from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_recs = read_jsonl(args.train)
    dev_recs = read_jsonl(args.dev)
    test_recs = read_jsonl(args.test)

    word2id = {"<PAD>": 0, "<UNK>": 1}
    char2id = {"<PAD>": 0, "<UNK>": 1}
    labels = sorted({t for r in train_recs for t in r["ner_tags"]})
    if "O" not in labels:
        labels.insert(0, "O")
    label2id = {l: i for i, l in enumerate(labels)}
    for r in train_recs:
        for w in r["tokens"]:
            word2id.setdefault(w, len(word2id))
            for ch in w:
                char2id.setdefault(ch, len(char2id))

    cfg = LANG_PRESETS[args.lang_preset]
    model = build_model(
        len(word2id), len(char2id), len(labels), labels,
        word_emb=cfg["word_emb"], char_emb=cfg["char_emb"], char_hidden=cfg["char_hidden"],
        dropout=args.dropout, constrained_bio=not args.unconstrained_bio,
    ).to(device)

    hits = 0
    if args.pretrained_vectors:
        mat, hits = _load_pretrained_word_vectors(args.pretrained_vectors, word2id, cfg["word_emb"])
        model.word_embed.weight.data.copy_(torch.tensor(mat, device=device))

    def batchify(recs: list[dict]):
        max_len = max(len(r["tokens"]) for r in recs)
        max_c = max(len(w) for r in recs for w in r["tokens"])
        w_t = torch.zeros((len(recs), max_len), dtype=torch.long, device=device)
        c_t = torch.zeros((len(recs), max_len, max_c), dtype=torch.long, device=device)
        y_t = torch.zeros((len(recs), max_len), dtype=torch.long, device=device)
        m_t = torch.zeros((len(recs), max_len), dtype=torch.bool, device=device)
        for bi, r in enumerate(recs):
            for ti, (w, tg) in enumerate(zip(r["tokens"], r["ner_tags"])):
                w_t[bi, ti] = word2id.get(w, 1)
                for ci, ch in enumerate(w):
                    c_t[bi, ti, ci] = char2id.get(ch, 1)
                y_t[bi, ti] = label2id.get(tg, label2id["O"])
                m_t[bi, ti] = True
        return w_t, c_t, y_t, m_t

    @torch.no_grad()
    def predict(recs: list[dict]) -> list[list[str]]:
        model.eval()
        preds: list[list[str]] = []
        for start in range(0, len(recs), args.batch_size):
            w_t, c_t, _, m_t = batchify(recs[start : start + args.batch_size])
            paths = model.crf.decode(model.emissions(w_t, c_t), m_t)
            preds.extend([[labels[i] for i in p] for p in paths])
        return preds

    best_dev = -1.0
    best_state = None
    for ep in range(args.epochs):
        model.train()
        lr_ep = args.lr / (1.0 + args.lr_decay * ep)
        opt = torch.optim.SGD(model.parameters(), lr=lr_ep, momentum=0.9, weight_decay=args.weight_decay)
        order = list(train_recs)
        random.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            w_t, c_t, y_t, m_t = batchify(order[start : start + args.batch_size])
            opt.zero_grad()
            loss = model.crf.neg_log_likelihood(model.emissions(w_t, c_t), y_t, m_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        dev_rep = evaluate_all([r["ner_tags"] for r in dev_recs], predict(dev_recs))
        dev_f1 = dev_rep["strict_span"]["micro_f1"]
        if dev_f1 >= best_dev:
            best_dev = dev_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_rep = evaluate_all([r["ner_tags"] for r in test_recs], predict(test_recs))
    test_rep["best_dev_micro_f1"] = best_dev
    test_rep["pretrained_vocab_hits"] = hits
    test_rep["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(test_rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(test_rep, indent=2))


if __name__ == "__main__":
    main()
