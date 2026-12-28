"""BIO transition constraints, illegal-jump auditing, and constrained Viterbi decoding."""

from __future__ import annotations

import numpy as np


def split_bio(tag: str) -> tuple[str, str]:
    if tag == "O":
        return "O", ""
    prefix, sep, label = tag.partition("-")
    if sep != "-" or prefix not in ("B", "I") or not label:
        raise ValueError(f"Malformed BIO tag: {tag!r}")
    return prefix, label


def is_valid_transition(prev_tag: str, curr_tag: str) -> bool:
    """Valid BIO2 transitions: reject O->I-X and B-X/I-X -> I-Y (X != Y)."""
    p_pre, p_lbl = split_bio(prev_tag)
    c_pre, c_lbl = split_bio(curr_tag)
    if c_pre == "I":
        if p_pre == "O":
            return False
        if p_lbl != c_lbl:
            return False
    return True


def is_valid_start(tag: str) -> bool:
    return split_bio(tag)[0] != "I"


def build_bio_transition_mask(id2label: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (allowed_start[C], allowed_trans[C, C]) boolean masks."""
    n = len(id2label)
    start = np.array([is_valid_start(t) for t in id2label], dtype=bool)
    trans = np.zeros((n, n), dtype=bool)
    for i, prev_t in enumerate(id2label):
        for j, curr_t in enumerate(id2label):
            trans[i, j] = is_valid_transition(prev_t, curr_t)
    return start, trans


def find_illegal_bio_transitions(tag_sequences: list[list[str]]) -> list[dict]:
    """Audit predicted tag sequences for illegal BIO starts/jumps."""
    issues: list[dict] = []
    for s_idx, seq in enumerate(tag_sequences):
        if not seq:
            continue
        if not is_valid_start(seq[0]):
            issues.append({"sent_idx": s_idx, "pos": 0, "prev": "<BOS>", "curr": seq[0]})
        for pos in range(1, len(seq)):
            if not is_valid_transition(seq[pos - 1], seq[pos]):
                issues.append({
                    "sent_idx": s_idx,
                    "pos": pos,
                    "prev": seq[pos - 1],
                    "curr": seq[pos],
                })
    return issues


def constrained_viterbi_decode(
    emissions: np.ndarray,
    id2label: list[str],
    transitions: np.ndarray | None = None,
    constrained: bool = True,
) -> list[str]:
    """Decode [seq_len, num_labels] scores with optional BIO validity mask.

    If `transitions` is None, decodes emission scores directly with hard BIO constraints
    (equivalent to CRF transition matrix = 0 on allowed edges, -inf on illegal edges).
    """
    seq_len, num_labels = emissions.shape
    if seq_len == 0:
        return []
    if transitions is None:
        trans = np.zeros((num_labels, num_labels), dtype=np.float64)
    else:
        trans = np.asarray(transitions, dtype=np.float64).copy()
    start_scores = np.zeros(num_labels, dtype=np.float64)

    if constrained:
        allowed_start, allowed_trans = build_bio_transition_mask(id2label)
        start_scores[~allowed_start] = -1e18
        trans[~allowed_trans] = -1e18

    dp = np.full((seq_len, num_labels), -1e18, dtype=np.float64)
    backptr = np.zeros((seq_len, num_labels), dtype=np.int64)
    dp[0] = start_scores + emissions[0]

    for t in range(1, seq_len):
        # scores[i, j] = dp[t-1, i] + trans[i, j]
        scores = dp[t - 1, :, None] + trans
        backptr[t] = np.argmax(scores, axis=0)
        dp[t] = scores[backptr[t], np.arange(num_labels)] + emissions[t]

    path = [0] * seq_len
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(seq_len - 2, -1, -1):
        path[t] = int(backptr[t + 1, path[t + 1]])
    return [id2label[i] for i in path]


def repair_bio_sequence(tags: list[str]) -> list[str]:
    """Minimal repair converting illegal O->I-X or B-X/I-X->I-Y into B-Y."""
    repaired: list[str] = []
    for i, tag in enumerate(tags):
        pre, lbl = split_bio(tag)
        if pre == "I" and (i == 0 or not is_valid_transition(repaired[-1], tag)):
            repaired.append(f"B-{lbl}")
        else:
            repaired.append(tag)
    return repaired
