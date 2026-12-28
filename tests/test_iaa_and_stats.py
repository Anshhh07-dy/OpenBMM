from evaluation.agreement.iaa import compute_iaa
from evaluation.significance.stats import (
    approximate_randomization_test,
    bootstrap_single_model_ci,
    paired_bootstrap_ci,
    summarize_seeds,
)


def test_iaa_separates_all_token_vs_entity_only_kappa():
    # Lots of O agreement, partial disagreement on entities -> entity-only Kappa < all-token Kappa
    a = [["O"] * 10 + ["B-PER", "B-LOC", "O", "B-ORG"]]
    b = [["O"] * 10 + ["B-PER", "B-PER", "O", "O"]]
    iaa = compute_iaa(a, b, ["s0"])
    assert iaa["cohen_kappa_all_tokens"] > iaa["cohen_kappa_entity_only"]
    assert iaa["span_matches"] == 1
    assert len(iaa["disagreements"]) == 2
    types = {d["type"] for d in iaa["disagreements"]}
    assert types == {"LABEL_MISMATCH", "A_ONLY"}


def test_bootstrap_and_randomization_detect_clear_gap():
    y_true = [["B-PER", "O", "B-LOC"] for _ in range(20)]
    good = [["B-PER", "O", "B-LOC"] for _ in range(20)]
    bad = [["O", "O", "O"] for _ in range(20)]

    ci = paired_bootstrap_ci(y_true, good, bad, n_bootstrap=300, seed=0)
    assert ci["diff_a_minus_b"] == 1.0
    assert ci["ci_low"] == 1.0 and ci["ci_high"] == 1.0

    ar = approximate_randomization_test(y_true, good, bad, n_iters=300, seed=0)
    assert ar["p_value"] < 0.01

    single = bootstrap_single_model_ci(y_true, good, n_bootstrap=200, seed=0)
    assert single["micro_f1"] == 1.0

    s = summarize_seeds([0.70, 0.72, 0.74, 0.71, 0.73])
    assert s["n_seeds"] == 5 and abs(s["mean"] - 0.72) < 1e-9
