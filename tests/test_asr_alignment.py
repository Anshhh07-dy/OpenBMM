from speech.spoken_ner.eval_spoken_ner import evaluate_spoken_ner_corpus
from speech.transcript_alignment.align_entities import (
    compute_orth_normalized_wer,
    compute_wer,
    decompose_utterance_entity_errors,
)


def test_orth_variant_vs_destructive_asr_error_taxonomy():
    # Spelling-only variant without cluster change: सरस्वती -> सरस्वति (ि/ी)
    ref = ["सरस्वती", "पटना", "गइली"]
    tags = ["B-PER", "B-LOC", "O"]
    hyp = ["सरस्वति", "पटना", "गइली"]
    pred = ["B-PER", "B-LOC", "O"]

    assert compute_wer(ref, hyp) > 0.0
    assert compute_orth_normalized_wer(ref, hyp) == 0.0
    assert compute_orth_normalized_wer(ref, ["सरस्बती", "पटना", "गइली"]) == 0.0
    assert compute_orth_normalized_wer(ref, ["सरसवती", "पटना", "गइली"], fold_virama=False) > 0.0
    assert compute_orth_normalized_wer(ref, ["सरसवती", "पटना", "गइली"], fold_virama=True) == 0.0

    dec = decompose_utterance_entity_errors(ref, tags, hyp, pred)
    assert dec["counts"]["ORTH_VARIANT_ASR_SUB"] == 1
    assert dec["counts"]["ORTH_VARIANT_ASR_SUB__EXACT"] == 1
    assert dec["counts"]["RECOVERED_EXACT"] == 1
    assert dec["counts"]["RECOVERED_STRICT_TEXT"] == 1
    assert dec["counts"]["RECOVERED_ORTH_TOLERANT"] == 2

    # fold_virama propagates into entity classification
    dec_v0 = decompose_utterance_entity_errors(ref, tags, ["सरसवती", "पटना", "गइली"], pred, fold_virama=False)
    dec_v1 = decompose_utterance_entity_errors(ref, tags, ["सरसवती", "पटना", "गइली"], pred, fold_virama=True)
    assert dec_v0["counts"].get("INTERNAL_ASR_SUB") == 1
    assert dec_v1["counts"].get("ORTH_VARIANT_ASR_SUB") == 1

    # Deletion + clean-ASR miss
    dec2 = decompose_utterance_entity_errors(
        ["राम", "पटना", "गइले"],
        ["B-PER", "B-LOC", "O"],
        ["राम", "गइले"],
        ["O", "O"],
    )
    assert dec2["counts"]["ASR_DELETION"] == 1
    assert dec2["counts"]["NER_MISS_ON_CLEAN_ASR"] == 1

    rep = evaluate_spoken_ner_corpus([
        {"tokens": ref, "ner_tags": tags, "gold_pred_tags": tags, "asr_tokens": hyp, "asr_pred_tags": pred},
        {"tokens": ["राम", "पटना", "गइले"], "ner_tags": ["B-PER", "B-LOC", "O"], "gold_pred_tags": ["B-PER", "B-LOC", "O"], "asr_tokens": ["राम", "गइले"], "asr_pred_tags": ["O", "O"]},
    ])
    assert rep["orth_variant_asr_sub_exact_recovery_rate"] == 1.0
    assert rep["strict_asr_ner"]["f1"] < rep["orth_tolerant_asr_ner"]["f1"]
    assert rep["downstream_delta_f1"] > rep["downstream_delta_f1_orth_tolerant"] > 0.0
    assert abs(rep["corpus_wer"] - (2 / 6)) < 1e-9


def test_corrupted_asr_sub_and_deletion_are_not_credited_as_true_positives():
    # Gold entity "पटना" substituted with wrong city "मुंबई" and still tagged LOC
    dec_sub = decompose_utterance_entity_errors(["पटना", "गइले"], ["B-LOC", "O"], ["मुंबई", "गइले"], ["B-LOC", "O"])
    assert dec_sub["counts"]["INTERNAL_ASR_SUB"] == 1
    assert dec_sub["counts"].get("RECOVERED_PROJECTED_SPAN") == 1
    assert dec_sub["counts"].get("RECOVERED_STRICT_TEXT", 0) == 0
    assert dec_sub["counts"].get("RECOVERED_ORTH_TOLERANT", 0) == 0

    # Multi-token gold entity partially deleted: "नई दिल्ली स्टेशन" -> "नई स्टेशन"
    dec_del = decompose_utterance_entity_errors(
        ["नई", "दिल्ली", "स्टेशन"], ["B-LOC", "I-LOC", "I-LOC"],
        ["नई", "स्टेशन"], ["B-LOC", "I-LOC"],
    )
    assert dec_del["counts"]["ASR_DELETION"] == 1
    assert dec_del["counts"].get("RECOVERED_STRICT_TEXT", 0) == 0
    assert dec_del["counts"].get("RECOVERED_ORTH_TOLERANT", 0) == 0

    rep = evaluate_spoken_ner_corpus([
        {"tokens": ["पटना", "गइले"], "ner_tags": ["B-LOC", "O"], "gold_pred_tags": ["B-LOC", "O"], "asr_tokens": ["मुंबई", "गइले"], "asr_pred_tags": ["B-LOC", "O"]},
        {"tokens": ["नई", "दिल्ली", "स्टेशन"], "ner_tags": ["B-LOC", "I-LOC", "I-LOC"], "gold_pred_tags": ["B-LOC", "I-LOC", "I-LOC"], "asr_tokens": ["नई", "स्टेशन"], "asr_pred_tags": ["B-LOC", "I-LOC"]},
    ])
    assert rep["strict_asr_ner"]["f1"] == 0.0
    assert rep["orth_tolerant_asr_ner"]["f1"] == 0.0
    assert rep["projected_span_diagnostic"]["f1"] == 1.0


def test_exclusive_three_pass_matching_prevents_double_counting_and_boundary_stealing():
    # Two gold entities share same projected span if second token aligns? Construct overlapping boundary case:
    # Gold: [A] PER at 0..1, [B C] LOC at 1..3. Pred: [A B] LOC at 0..2, [C] LOC at 2..3.
    # Also force identical proj_bounds is rare under 1-to-1 Levenshtein, so verify exact-before-boundary:
    # Gold0=[A] (0..1, PER), Gold1=[B] (1..2, LOC); Pred=[A B] (0..2, PER), [B] (1..2, LOC)
    # Naive sequential matching would let Gold0 steal Pred[0..2] (ok), whereas if Gold0=[A B](0..2,PER) and Gold1=[B](1..2,LOC) -> can't overlap in BIO.
    # Test non-stealing when Pred0=[A B] covers Gold0(0..1) and Gold1(1..2): only one can claim Pred0, never both!
    dec = decompose_utterance_entity_errors(
        ["राम", "पटना"],
        ["B-PER", "B-LOC"],
        ["राम", "पटना"],
        ["B-LOC", "I-LOC"],
    )
    assert dec["counts"]["SPURIOUS_ASR_ENTITY"] == 0
    assert dec["counts"].get("NER_BOUNDARY_ERROR", 0) == 1
    assert dec["counts"].get("NER_MISS_ON_CLEAN_ASR", 0) == 1
    assert dec["counts"].get("RECOVERED_STRICT_TEXT", 0) == 0
    # Verify exact match + boundary overlap invariants
    rep = evaluate_spoken_ner_corpus([
        {"tokens": ["राम", "पटना"], "ner_tags": ["B-PER", "B-LOC"], "gold_pred_tags": ["B-PER", "B-LOC"], "asr_tokens": ["राम", "पटना"], "asr_pred_tags": ["B-LOC", "I-LOC"]},
    ])
    for key in ("strict_asr_ner", "orth_tolerant_asr_ner", "projected_span_diagnostic"):
        assert 0.0 <= rep[key]["precision"] <= 1.0
        assert 0.0 <= rep[key]["recall"] <= 1.0
        assert 0.0 <= rep[key]["f1"] <= 1.0
