import numpy as np

from evaluation.macro_f1.entity_metrics import compute_entity_macro_report
from evaluation.span_metrics.bio_constraints import (
    constrained_viterbi_decode,
    find_illegal_bio_transitions,
    repair_bio_sequence,
)
from evaluation.span_metrics.scorers import (
    evaluate_all,
    evaluate_legacy_token_metrics,
    evaluate_strict_spans,
)


def test_illegal_bio_detection_and_repair():
    preds = [["B-Count", "I-Person", "O", "I-Location"]]
    issues = find_illegal_bio_transitions(preds)
    assert len(issues) == 2
    assert issues[0]["prev"] == "B-Count" and issues[0]["curr"] == "I-Person"
    assert issues[1]["prev"] == "O" and issues[1]["curr"] == "I-Location"
    repaired = repair_bio_sequence(preds[0])
    assert repaired == ["B-Count", "B-Person", "O", "B-Location"]
    assert find_illegal_bio_transitions([repaired]) == []


def test_constrained_viterbi_blocks_illegal_jump():
    id2label = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]
    # Step 0 strongly favors O; Step 1 favors I-LOC over B-LOC
    emissions = np.array([
        [5.0, 0.0, -5.0, 0.0, -5.0],
        [0.0, 0.0, -5.0, 1.0, 4.0],
    ])
    unc = constrained_viterbi_decode(emissions, id2label, constrained=False)
    con = constrained_viterbi_decode(emissions, id2label, constrained=True)
    assert unc == ["O", "I-LOC"]
    assert con == ["O", "B-LOC"]


def test_strict_span_taxonomy_and_legacy_dummy():
    y_true = [
        ["B-PER", "I-PER", "O", "B-LOC", "O", "O", "O", "O"],
        ["B-ORG", "I-ORG", "O", "B-CUL", "O", "O", "O", "O"],
    ]
    # Sent 0: PER exact match, LOC wrong type -> PER (incorrect_type)
    # Sent 1: ORG partial, CUL missed, spurious NUM at idx 6
    y_pred = [
        ["B-PER", "I-PER", "O", "B-PER", "O", "O", "O", "O"],
        ["B-ORG", "O", "O", "O", "O", "O", "B-NUM", "O"],
    ]
    res = evaluate_strict_spans(y_true, y_pred)
    assert res["error_taxonomy"] == {
        "correct": 1,
        "incorrect_type": 1,
        "partial": 1,
        "missed": 1,
        "spurious": 1,
    }
    assert res["strict_tp"] == 1
    assert res["exact_boundary_f1"] == 0.5  # 2 exact boundaries out of 4 gold / 4 pred

    macro = compute_entity_macro_report(res["per_class"], min_support_threshold=2)
    assert macro["num_gold_classes"] == 4
    assert macro["num_supported_classes"] == 0
    assert sorted(macro["zero_f1_classes"]) == ["CUL", "LOC", "ORG"]

    leg = evaluate_legacy_token_metrics(y_true, y_pred)
    assert leg["all_o_dummy_weighted_f1_incl_o"] > 0.4
    full = evaluate_all(y_true, y_pred)
    assert "strict_span" in full and "entity_macro" in full and "legacy_token" in full
