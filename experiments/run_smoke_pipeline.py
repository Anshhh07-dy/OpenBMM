"""End-to-end CPU smoke pipeline exercising Modules 1-6 on clearly labeled SYNTHETIC data.

IMPORTANT: Synthetic Devanagari records are used ONLY to verify code paths, schemas,
metrics, perturbations, alignment, and CRF execution. NEVER report smoke outputs as
empirical BMM benchmark results!
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from annotation.schema.mapping_validator import project_bio_tags, validate_schema
from baselines.crf.train_crf import leak_free_split, train_and_eval_crf
from datasets.annotations.format_converters import read_conll, write_conll, write_inception_tsv
from evaluation.agreement.iaa import compute_iaa
from evaluation.significance.stats import approximate_randomization_test, paired_bootstrap_ci
from experiments.forensic_reverify import run_audit
from experiments.transfer_matrix import compute_transfer_deltas
from robustness.orthography.devanagari_perturb import export_validation_sheet, perturb_sentence
from robustness.orthography.ors_metrics import evaluate_perturbation
from robustness.tokenization.fertility_audit import compute_fertility_stats, correlate_fertility_with_boundary_errors
from speech.spoken_ner.eval_spoken_ner import evaluate_spoken_ner_corpus


def make_synthetic_records() -> list[dict]:
    base = [
        (["सुरेन्द्र", "पटना", "में", "रहते", "हैं", "।"], ["B-PER", "B-LOC", "O", "O", "O", "O"]),
        (["सोनल", "बनारस", "गइली", "।"], ["B-PER", "B-LOC", "O", "O"]),
        (["राम", "किशन", "दिल्ली", "से", "आए", "।"], ["B-PER", "I-PER", "B-LOC", "O", "O", "O"]),
        (["बिहार", "सरकार", "₹२,०००", "दिहलस", "।"], ["B-ORG", "I-ORG", "B-NUM", "O", "O"]),
        (["छठ", "पूजा", "सावन", "महीना", "में", "।"], ["B-CUL", "I-CUL", "B-DAT", "I-DAT", "O", "O"]),
        (["पटना", "स्टेशन", "पर", "रमेश", "मिला", "।"], ["B-FAC", "I-FAC", "O", "B-PER", "O", "O"]),
        (["धान", "के", "खुरपका", "रोग", "भइल", "।"], ["B-BIO", "O", "B-BIO", "I-BIO", "O", "O"]),
        (["सरस्वती", "विश्वविद्यालय", "दरभंगा", "में", "बा", "।"], ["B-PER", "B-FAC", "B-LOC", "O", "O", "O"]),
        (["विमला", "रांची", "गइल", "बानी", "।"], ["B-PER", "B-LOC", "O", "O", "O"]),
        (["मोहन", "गया", "स्टेशन", "पहुंचले", "।"], ["B-PER", "B-FAC", "I-FAC", "O", "O"]),
        (["भारत", "सरकार", "५", "किलो", "चावल", "दिहलस", "।"], ["B-ORG", "I-ORG", "B-NUM", "I-NUM", "O", "O", "O"]),
        (["होली", "जनवरी", "के", "बाद", "आवेला", "।"], ["B-CUL", "B-DAT", "O", "O", "O", "O"]),
    ]
    recs = []
    for i in range(24):
        toks, tags = base[i % len(base)]
        recs.append({"id": f"SYNTH_{i:03d}", "lang": "bho_Deva", "tokens": list(toks), "ner_tags": list(tags)})
    return recs


def main() -> None:
    # 1. Forensic check
    preprint_json = Path("documentation/mundotiya2020_preprint_tables.json")
    audit = run_audit(json.loads(preprint_json.read_text(encoding="utf-8")))
    assert len(audit["checks_passed"]) == 6

    # 2. Schema + converters
    bio_tags = validate_schema()
    assert len(bio_tags) == 17
    recs = make_synthetic_records()
    assert project_bio_tags(["B-PER", "B-CUL", "I-CUL", "O"], "conll_hiner_3") == ["B-PER", "O", "O", "O"]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        write_conll(td / "s.conll", recs)
        reloaded = read_conll(td / "s.conll", default_lang="bho_Deva")
        assert len(reloaded) == len(recs)
        write_inception_tsv(td / "s.tsv", recs[:4])

        # 3. CRF baseline + constrained BIO + bootstrap CIs
        tr, dv, te = leak_free_split(recs, train_ratio=0.65, dev_ratio=0.10, seed=42)
        crf, pred_con, rep_con = train_and_eval_crf(tr, te, constrain_bio=True, seed=42)
        _, pred_unc, _ = train_and_eval_crf(tr, te, constrain_bio=False, seed=42)
        gold_te = [r["ner_tags"] for r in te]
        boot = paired_bootstrap_ci(gold_te, pred_con, pred_unc, n_bootstrap=200, seed=42)
        rand_p = approximate_randomization_test(gold_te, pred_con, pred_unc, n_iters=200, seed=42)

        # 3b. IAA
        noisy_b = [list(r["ner_tags"]) for r in te]
        if noisy_b and len(noisy_b[0]) > 1:
            noisy_b[0][0] = "O"
        iaa = compute_iaa(gold_te, noisy_b, [r["id"] for r in te])

        # 4. Orthographic perturbation + validation sheet + safe ORS + fertility
        all_edits = []
        var_recs = []
        for r in te:
            nt, ng, eds = perturb_sentence(r["tokens"], r["ner_tags"], "mixed_nonstandard", lang="bho_Deva")
            all_edits.extend(eds)
            var_recs.append({"id": r["id"], "tokens": nt, "ner_tags": ng})
        n_val = export_validation_sheet(all_edits, td / "val.csv")
        from baselines.crf.train_crf import sent2features

        pred_var = crf.predict([sent2features(r["tokens"]) for r in var_recs])
        ors_rep = evaluate_perturbation(gold_te, pred_con, [r["ner_tags"] for r in var_recs], pred_var, n_bootstrap=200)
        # Dummy character-chunk subword function purely for offline smoke test
        char_splitter = lambda w: [w[i : i + 2] for i in range(0, len(w), 2)] or [w]
        fert = compute_fertility_stats(te, char_splitter)
        corr = correlate_fertility_with_boundary_errors(te, pred_con, char_splitter)

        # 5. Transfer matrix stub math check
        t_delta = compute_transfer_deltas({"mono_bho": {"xlmr": [0.7, 0.72]}, "hi_to_bho": {"xlmr": [0.68, 0.69]}}, "mono_bho")

        # 6. Spoken NER alignment smoke test
        spoken_demo = [
            {
                "tokens": ["सुरेन्द्र", "पटना", "में", "हैं"],
                "ner_tags": ["B-PER", "B-LOC", "O", "O"],
                "gold_pred_tags": ["B-PER", "B-LOC", "O", "O"],
                "asr_tokens": ["सुरेन्द्र", "पटन", "में", "हैं"],
                "asr_pred_tags": ["B-PER", "O", "O", "O"],
            },
            {
                "tokens": ["सरस्वती", "विश्वविद्यालय", "गइली"],
                "ner_tags": ["B-PER", "B-FAC", "O"],
                "gold_pred_tags": ["B-PER", "B-FAC", "O"],
                "asr_tokens": ["सरस्वति", "बिस्वबिद्यालय", "गइली"],
                "asr_pred_tags": ["B-PER", "B-FAC", "O"],
            },
        ]
        spoken_rep = evaluate_spoken_ner_corpus(spoken_demo)

        summary = {
            "STATUS": "SYNTHETIC_SMOKE_TEST_ONLY",
            "module1_checks_passed": len(audit["checks_passed"]),
            "module2_bio_tag_count": len(bio_tags),
            "module2_iaa_entity_kappa": round(iaa["cohen_kappa_entity_only"], 4),
            "module3_crf_smoke_micro_f1": round(rep_con["strict_span"]["micro_f1"], 4),
            "module3_bootstrap_p": round(boot["p_value_bootstrap"], 4),
            "module3_rand_p": round(rand_p["p_value"], 4),
            "module4_validation_rows_exported": n_val,
            "module4_ors_overall": ors_rep["overall"],
            "module4_sentence_fertility_demo": round(fert["sentence_fertility_subwords_per_word"], 3),
            "module4_fertility_corr": corr,
            "module5_transfer_delta_demo": t_delta["hi_to_bho"]["xlmr"],
            "module6_spoken_demo_wer": round(spoken_rep["mean_wer"], 4),
            "module6_spoken_demo_orth_norm_wer": round(spoken_rep["mean_orth_norm_wer"], 4),
            "module6_spoken_demo_delta_f1": round(spoken_rep["downstream_delta_f1"], 4),
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
