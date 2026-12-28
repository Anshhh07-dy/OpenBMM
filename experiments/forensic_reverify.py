"""Primary-source forensic re-verification of Mundotiya et al. (arXiv:2009.06451v1).

Asserts internal table sums across Tables 1-4 and computes exact unweighted
22-class Macro-P/R/F1, trivial all-OTHER baselines, harmonic-mean diagnostics,
and zero-F1 / <50%-F1 tag inventories across Bhojpuri, Maithili, and Magahi
(Tables 6, 7, and 8). Writes verified results to documentation/forensic_metrics_verified.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "documentation" / "mundotiya2020_preprint_tables.json"
OUTPUT_JSON = ROOT / "documentation" / "forensic_metrics_verified.json"


def harmonic_mean(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def run_audit(data: dict[str, Any]) -> dict[str, Any]:
    t1 = data["table1_corpus"]
    t2 = data["table2_coarse"]
    t3 = data["table3_fine"]
    t4 = data["table4_splits"]
    t678 = data["tables_6_7_8_per_tag"]

    results: dict[str, Any] = {"languages": {}, "checks_passed": []}

    for lang in ("Bhojpuri", "Maithili", "Magahi"):
        c = t1[lang]
        coarse = t2[lang]
        assert c["entities"] + c["others"] == c["tokens"], f"Token sum mismatch for {lang}"
        results["checks_passed"].append(f"{lang}: entities + others == tokens ({c['tokens']})")

        coarse_sum = sum(coarse.values())
        assert coarse_sum == c["entities"], f"Table 2 mismatch for {lang}: {coarse_sum} != {c['entities']}"

        fine_by_group = {"ENAMEX": 0, "NUMEX": 0, "TIMEX": 0}
        fine_counts = {}
        for tag, info in t3.items():
            cnt = info[lang]
            fine_counts[tag] = cnt
            fine_by_group[info["group"]] += cnt
        assert fine_by_group == coarse, f"Table 3 vs Table 2 mismatch for {lang}: {fine_by_group} != {coarse}"
        results["checks_passed"].append(f"{lang}: Table 3 == Table 2 == Table 1 entities ({c['entities']})")

        # Split checks
        sp = t4[lang]
        sent_sum = sp["train"]["sentences"] + sp["test"]["sentences"]
        tok_sum = sp["train"]["tokens"] + sp["test"]["tokens"]
        typ_sum = sp["train"]["types"] + sp["test"]["types"]
        assert tok_sum == c["tokens"], f"Table 4 token sum mismatch for {lang}: {tok_sum} != {c['tokens']}"
        sent_diff = sent_sum - c["sentences"]
        train_sent_pct = 100.0 * sp["train"]["sentences"] / sent_sum
        types_eq_total = (typ_sum == c["types"])

        # All-OTHER dummy baseline under corpus class proportion
        p_other = c["others"] / c["tokens"]
        f1_other = harmonic_mean(p_other, 1.0)
        all_other_weighted_f1 = p_other * f1_other * 100.0
        entity_pct = 100.0 * c["entities"] / c["tokens"]
        person_share_of_entities = 100.0 * fine_counts["Person"] / c["entities"]

        # Rare tag statistics
        lt_50 = sorted([t for t, v in fine_counts.items() if v < 50])
        lt_100 = sorted([t for t, v in fine_counts.items() if v < 100])
        single_token_tags = sorted([t for t, v in fine_counts.items() if v == 1])

        # Per-tag Tables 6/7/8 analysis
        perf = t678[lang]
        tags_dict = perf["tags"]
        assert len(tags_dict) == 22, f"Expected 22 tags for {lang}"

        model_stats: dict[str, Any] = {}
        for m in ("crf", "dl"):
            ps = [vals[m][0] for vals in tags_dict.values()]
            rs = [vals[m][1] for vals in tags_dict.values()]
            fs = [vals[m][2] for vals in tags_dict.values()]
            macro_p = sum(ps) / 22.0
            macro_r = sum(rs) / 22.0
            macro_f1 = sum(fs) / 22.0
            zero_tags = sorted([t for t, vals in tags_dict.items() if vals[m][2] == 0.0])
            below_50 = sorted([t for t, vals in tags_dict.items() if vals[m][2] < 50.0])
            rep_no_other = perf["reported_non_other_avg"][m]
            rep_incl_other = perf["reported_incl_other_avg"][m]
            hm_no_other = harmonic_mean(rep_no_other[0], rep_no_other[1])
            model_stats[m] = {
                "macro_p_22": round(macro_p, 2),
                "macro_r_22": round(macro_r, 2),
                "macro_f1_22": round(macro_f1, 2),
                "zero_f1_count": len(zero_tags),
                "zero_f1_tags": zero_tags,
                "below_50_f1_count": len(below_50),
                "reported_non_other_p_r_f1": rep_no_other,
                "harmonic_mean_of_reported_non_other_pr": round(hm_no_other, 2),
                "hm_minus_reported_f1_pp": round(hm_no_other - rep_no_other[2], 2),
                "reported_incl_other_f1": rep_incl_other[2],
                "delta_over_all_other_dummy_pp": round(rep_incl_other[2] - all_other_weighted_f1, 2),
                "macro_f1_gap_vs_reported_incl_other_pp": round(rep_incl_other[2] - macro_f1, 2),
            }

        results["languages"][lang] = {
            "entity_pct": round(entity_pct, 2),
            "other_pct": round(p_other * 100.0, 2),
            "person_share_of_entities_pct": round(person_share_of_entities, 2),
            "mean_tokens_per_sentence": round(c["tokens"] / c["sentences"], 2),
            "table4_sent_sum_minus_table1": sent_diff,
            "train_sentence_pct": round(train_sent_pct, 2),
            "table4_types_sum_equals_table1_types": types_eq_total,
            "oov_pct": sp["oov_pct"],
            "tags_lt_50_count": len(lt_50),
            "tags_lt_50": lt_50,
            "tags_lt_100_count": len(lt_100),
            "tags_eq_1": single_token_tags,
            "all_other_dummy_f1_other_pct": round(f1_other * 100.0, 2),
            "all_other_dummy_weighted_f1_pct": round(all_other_weighted_f1, 2),
            "models": model_stats,
        }

    return results


def main() -> None:
    data = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    results = run_audit(data)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(results['checks_passed'])} structural checks. Saved -> {OUTPUT_JSON}")
    for lang, info in results["languages"].items():
        print(
            f"\n[{lang}] entity%={info['entity_pct']}% | OTHER%={info['other_pct']}% | "
            f"All-OTHER wF1={info['all_other_dummy_weighted_f1_pct']}% | "
            f"train_sent%={info['train_sentence_pct']}% | sent_diff={info['table4_sent_sum_minus_table1']} | "
            f"types_sum==T1:{info['table4_types_sum_equals_table1_types']}"
        )
        for m in ("crf", "dl"):
            ms = info["models"][m]
            print(
                f"  {m.upper():3s}: incl-O F1={ms['reported_incl_other_f1']}% "
                f"(+{ms['delta_over_all_other_dummy_pp']} pp vs dummy) | "
                f"non-O wF1={ms['reported_non_other_p_r_f1'][2]}% "
                f"(HM={ms['harmonic_mean_of_reported_non_other_pr']}%, gap={ms['hm_minus_reported_f1_pp']} pp) | "
                f"22-class Macro P/R/F1={ms['macro_p_22']}/{ms['macro_r_22']}/{ms['macro_f1_22']}% | "
                f"zero-F1={ms['zero_f1_count']}/22 | <50%={ms['below_50_f1_count']}/22"
            )


if __name__ == "__main__":
    main()
