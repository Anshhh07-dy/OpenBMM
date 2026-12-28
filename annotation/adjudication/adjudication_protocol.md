# Adjudication Protocol (OpenBMM-NER)

## Workflow
1. **Independent pass:** Two native annotators (`A1`, `A2`) label the same batch blindly (`100%` of Tier 1 parallel test set; `>=25%` stratified sample of Tier 2 native & spoken sets).
2. **Automated disagreement report:** Run `evaluation/agreement/iaa.py` to output:
   - All-token Cohen's Kappa (BIO tag level)
   - **Entity-only Cohen's Kappa** (positions where at least one annotator assigned non-`O`)
   - Strict span-level pairwise F1 (exact `(start, end, label)`)
   - Disagreement CSV categorized as `BOUNDARY_MISMATCH`, `LABEL_MISMATCH`, `A1_ONLY`, `A2_ONLY`.
3. **Adjudication session:** A third native linguist (or lead researcher + both annotators) resolves every disagreement **without seeing model predictions**, logging:
   ```json
   {"id": "bho_flores_0042", "tokens": ["..."], "span": [3, 4], "a1": "B-LOC", "a2": "B-FAC", "gold": "B-FAC", "reason": "named railway station = FAC per §2", "guideline_update": false}
   ```
4. **Release rule:** Release raw anonymized annotator JSONLs (`annotators_*.jsonl`, mirroring `NepLRL-NER`'s transparent best practice) alongside adjudicated gold JSONLs (`bio_*.jsonl` and `spans_*.jsonl`).
5. **Guideline versioning:** Any rule clarification triggered by adjudication bumps the minor version (`v1.0 -> v1.1`) and triggers a consistency sweep over already-annotated sentences matching that pattern.
