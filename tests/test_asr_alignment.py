from speech.spoken_ner.eval_spoken_ner import evaluate_spoken_ner_corpus
from speech.transcript_alignment.align_entities import (
    compute_orth_normalized_wer,
    compute_wer,
    decompose_utterance_entity_errors,
)


def test_orth_variant_vs_destructive_asr_error_taxonomy():
    # Spelling-only variant without cluster change: सरस्वती -> सरस्वति (ि/ी) / पटना -> पटना
    ref = ["सरस्वती", "पटना", "गइली"]
    tags = ["B-PER", "B-LOC", "O"]
    hyp = ["सरस्वति", "पटना", "गइली"]
    pred = ["B-PER", "B-LOC", "O"]

    assert compute_wer(ref, hyp) > 0.0
    assert compute_orth_normalized_wer(ref, hyp) == 0.0
    # Virama-dropped schwa variant requires fold_virama=True
    assert compute_orth_normalized_wer(ref, ["सरस्बती", "पटना", "गइली"]) == 0.0
    assert compute_orth_normalized_wer(ref, ["सरसवती", "पटना", "गइली"], fold_virama=False) > 0.0
    assert compute_orth_normalized_wer(ref, ["सरसवती", "पटना", "गइली"], fold_virama=True) == 0.0

    dec = decompose_utterance_entity_errors(ref, tags, hyp, pred)
    assert dec["counts"]["ORTH_VARIANT_ASR_SUB"] == 1
    assert dec["counts"]["ORTH_VARIANT_ASR_SUB__EXACT"] == 1
    assert dec["counts"]["RECOVERED_EXACT"] == 1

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
    assert rep["downstream_delta_f1"] > 0.0
