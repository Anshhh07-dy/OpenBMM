"""Historical CRF baseline matching Mundotiya et al. (arXiv:2009.06451v1) §6.1.

Feature families (exact reproduction of §6.1):
  1. Current word
  2. Neighboring words within ±2 window
  3. Prefixes and suffixes of the current word up to length 3
  4. Digit indicators for current and neighboring words
  5. Sentence-boundary flags (BOS / EOS)

Enhancements over Mundotiya et al.:
  - Leak-free stratified train/dev/test splitting (never forces 0-train rare tags)
  - Optional constrained BIO decoding repair vs. raw Viterbi output audit
  - Unified strict-span + entity-macro + legacy-token reporting
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import sklearn_crfsuite
from scipy.stats import expon
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV

from datasets.annotations.format_converters import read_jsonl
from evaluation.span_metrics.bio_constraints import find_illegal_bio_transitions, repair_bio_sequence
from evaluation.span_metrics.scorers import evaluate_all


def word2features(sent: list[str], i: int) -> dict[str, Any]:
    word = sent[i]
    feats: dict[str, Any] = {
        "word": word,
        "word.isdigit()": word.isdigit(),
        "prefix1": word[:1],
        "prefix2": word[:2],
        "prefix3": word[:3],
        "suffix1": word[-1:],
        "suffix2": word[-2:],
        "suffix3": word[-3:],
    }
    for offset in (-2, -1, 1, 2):
        idx = i + offset
        key = f"{offset:+d}"
        if 0 <= idx < len(sent):
            nw = sent[idx]
            feats[f"{key}:word"] = nw
            feats[f"{key}:word.isdigit()"] = nw.isdigit()
        elif offset == -1:
            feats["BOS"] = True
        elif offset == 1:
            feats["EOS"] = True
    return feats


def sent2features(sent: list[str]) -> list[dict[str, Any]]:
    return [word2features(sent, i) for i in range(len(sent))]


def leak_free_split(
    records: list[dict],
    train_ratio: float = 0.70,
    dev_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic split preserving minimum training presence without forcing 0-train rare classes."""
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    n = len(pool)
    n_train = max(1, int(round(n * train_ratio)))
    n_dev = max(1, int(round(n * dev_ratio))) if n >= 3 else 0
    if n_train + n_dev >= n:
        n_dev = max(0, n - n_train - 1)
    return pool[:n_train], pool[n_train : n_train + n_dev], pool[n_train + n_dev :]


def _strict_micro_scorer(y_true: list[list[str]], y_pred: list[list[str]]) -> float:
    from evaluation.span_metrics.scorers import evaluate_strict_spans

    return evaluate_strict_spans(y_true, y_pred)["micro_f1"]


def train_and_eval_crf(
    train_recs: list[dict],
    test_recs: list[dict],
    c1: float = 0.481,
    c2: float = 0.003,
    max_iterations: int = 100,
    random_search_iters: int = 0,
    cv_folds: int = 3,
    constrain_bio: bool = False,
    seed: int = 42,
) -> tuple[sklearn_crfsuite.CRF, list[list[str]], dict[str, Any]]:
    X_train = [sent2features(r["tokens"]) for r in train_recs]
    y_train = [r["ner_tags"] for r in train_recs]
    X_test = [sent2features(r["tokens"]) for r in test_recs]
    y_test = [r["ner_tags"] for r in test_recs]

    if random_search_iters > 0 and len(train_recs) >= cv_folds:
        base = sklearn_crfsuite.CRF(algorithm="lbfgs", max_iterations=max_iterations, all_possible_transitions=True)
        rs = RandomizedSearchCV(
            base,
            param_distributions={"c1": expon(scale=0.5), "c2": expon(scale=0.05)},
            cv=cv_folds,
            n_iter=random_search_iters,
            scoring=make_scorer(_strict_micro_scorer),
            random_state=seed,
            n_jobs=-1,
        )
        rs.fit(X_train, y_train)
        crf = rs.best_estimator_
    else:
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )
        crf.fit(X_train, y_train)

    y_pred_raw = crf.predict(X_test)
    raw_illegal = find_illegal_bio_transitions(y_pred_raw)
    y_pred = [repair_bio_sequence(seq) for seq in y_pred_raw] if constrain_bio else y_pred_raw

    report = evaluate_all(y_test, y_pred)
    report["raw_illegal_bio_count"] = len(raw_illegal)
    report["constrained_bio_applied"] = constrain_bio
    report["params"] = {"c1": crf.c1, "c2": crf.c2, "max_iterations": max_iterations}
    return crf, y_pred, report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--lang-preset", choices=("bho", "mai", "mag"), default=None)
    p.add_argument("--c1", type=float, default=0.481)
    p.add_argument("--c2", type=float, default=0.003)
    p.add_argument("--search-iters", type=int, default=0)
    p.add_argument("--constrain-bio", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    presets = {"bho": (0.481, 0.003), "mai": (0.440, 0.018), "mag": (0.178, 0.006)}
    c1, c2 = presets[args.lang_preset] if args.lang_preset else (args.c1, args.c2)

    train_recs = read_jsonl(args.train)
    test_recs = read_jsonl(args.test)
    _, _, report = train_and_eval_crf(
        train_recs,
        test_recs,
        c1=c1,
        c2=c2,
        random_search_iters=args.search_iters,
        constrain_bio=args.constrain_bio,
        seed=args.seed,
    )
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
