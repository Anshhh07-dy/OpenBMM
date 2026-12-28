from pathlib import Path
import tempfile

from robustness.clitics.clitic_rules import fuse_detached_postposition
from robustness.orthography.devanagari_perturb import export_validation_sheet, perturb_sentence
from robustness.orthography.ors_metrics import compute_safe_ors
from robustness.tokenization.fertility_audit import compute_fertility_stats, correlate_fertility_with_boundary_errors


def test_clitic_fusion_preserves_bio_alignment():
    toks = ["सुरेन्द्र", "पटना", "में", "गइले"]
    tags = ["B-PER", "B-LOC", "O", "O"]
    nt, ng, edits = fuse_detached_postposition(toks, tags)
    assert nt == ["सुरेन्द्र", "पटनामें", "गइले"]
    assert ng == ["B-PER", "B-LOC", "O"]
    assert len(edits) == 1 and edits[0]["approved"] is None


def test_all_seven_perturbation_families_and_validation_export():
    toks = ["सरस्वती", "सीता", "बसंती", "पटना", "में", "गइली"]
    tags = ["B-PER", "B-PER", "B-PER", "B-LOC", "O", "O"]
    edits = []
    for fam in ("standard", "vowel_length", "nasalization", "substitution", "clitic_fusion", "dialectal_variant", "mixed_nonstandard"):
        nt, ng, ed = perturb_sentence(toks, tags, fam, lang="bho_Deva")
        assert len(nt) == len(ng)
        edits.extend(ed)
    with tempfile.TemporaryDirectory() as tmp:
        n = export_validation_sheet(edits, Path(tmp) / "val.csv")
        assert n >= 2


def test_safe_ors_flags_degenerate_and_gt_one():
    deg = compute_safe_ors(0.05, 0.02, min_baseline_f1=0.10)
    assert deg["ors"] is None and deg["degenerate_baseline"] is True

    imp = compute_safe_ors(0.70, 0.77, min_baseline_f1=0.10)
    assert imp["ors"] > 1.0 and imp["exceeds_one"] is True

    norm = compute_safe_ors(0.80, 0.60, min_baseline_f1=0.10)
    assert abs(norm["ors"] - 0.75) < 1e-9 and abs(norm["delta_f1"] - 0.20) < 1e-9


def test_fertility_and_boundary_correlation():
    recs = [
        {"tokens": ["क", "ख"], "ner_tags": ["B-PER", "O"]},
        {"tokens": ["कखगघङच", "ख"], "ner_tags": ["B-PER", "O"]},
        {"tokens": ["कखगघङचछज", "ख"], "ner_tags": ["B-PER", "O"]},
        {"tokens": ["कख", "ख"], "ner_tags": ["B-PER", "O"]},
    ]
    preds = [
        ["B-PER", "O"],
        ["O", "O"],
        ["O", "O"],
        ["B-PER", "O"],
    ]
    splitter = lambda w: list(w)
    stats = compute_fertility_stats(recs, splitter, english_parallel_counts=[2, 2, 2, 2])
    assert stats["english_parity_ratio"] > 1.0
    corr = correlate_fertility_with_boundary_errors(recs, preds, splitter)
    assert corr["spearman_rho"] is not None and corr["spearman_rho"] > 0.5
