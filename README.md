# OpenBMM — Reconstructing and Rethinking Named Entity Recognition for Bhojpuri, Maithili, and Magahi

A reproducible research codebase covering **all six modules** of the scientific reconstruction of Mundotiya et al. (*arXiv:2009.06451v1*; *ACM TALLIP* 2023, DOI `10.1145/3533428`), targeting Q1 NLP/CL and speech venues.

> **Scientific Integrity Notice:** All Module 1 forensic statistics and Dec 28, 2026 repository/dataset checks are verified directly from primary sources. **No gold human annotations, Cohen's Kappa values, or GPU transformer F1 scores have been fabricated.** Pending human-annotation and GPU runs are explicitly marked `[PENDING]`. CPU smoke tests use clearly labeled synthetic Devanagari fixtures only to validate pipeline correctness.

## Modules & Quick Start

```bash
pip install -r requirements.txt
# GPU / Hugging Face / Whisper optional dependencies:
# pip install -r requirements-gpu.txt

make audit          # Verify Module 1 Mundotiya et al. (2020) Tables 1-8 forensics
make schema-check   # Validate 8-class <-> CLIA-22 <-> HiNER-3 <-> NepLRL-5 schema
make test           # Run full pytest suite across all 6 modules
make smoke          # Run end-to-end synthetic CPU smoke pipeline
make pilot-demo     # Export sample INCEpTION WebAnno TSV pilot pack
```

## Repository Structure

| Path | Module | Purpose |
| --- | --- | --- |
| `documentation/` | Module 1 | Primary-source forensic audit, verified JSON tables, live Dec 2026 artifact audit, author outreach email, data/model cards, venue strategy |
| `annotation/` | Module 2 | 8-class hierarchical schema, validator/projector, annotation guidelines (Devanagari enclitics/homographs), adjudication protocol, INCEpTION tagset |
| `datasets/` | Module 2 & 6 | `FLORES+` parallel loader, `HPLT v3.0`/Wikipedia open sampler, `RESPIN-S1.0`/`VAANI` manifest builder, JSONL/CoNLL/WebAnno converters, pilot generator |
| `evaluation/` | Module 3 | Strict `seqeval`/nervaluate span scorer, constrained BIO Viterbi & illegal-jump auditor, entity macro-F1, all-token & entity-only Cohen's Kappa, bootstrap CIs & approximate randomization |
| `baselines/` | Module 3 | Historical 5-feature CRF, PyTorch `LSTM-CNNs-CRF` (Table 5 dims + pretrained-emb flag), unified HF transformer trainer (`mBERT`, `XLM-R`, `MuRIL`, `IndicBERTv2`, `Glot500-m`), LAPT MLM, zero-shot Hindi, LLM+LoRA |
| `robustness/` | Module 4 | 7-family Devanagari perturbation engine, BMM clitic fusion rules, native-speaker validation CSV exporter, safe `ORS` & paired `ΔF1`, subword fertility & boundary-error correlation |
| `configs/experiments/` & `experiments/` | Module 5 | Full cross-lingual transfer YAML matrix (`Hi→BMM`, `Mai↔Bho`, joint/mono, zero/few-shot, LAPT, LoRA) & negative-transfer analyzer |
| `speech/` | Module 6 | Whisper/E-Branchformer inference wrapper, Levenshtein gold-to-ASR entity aligner (with Devanagari orthographic-equivalent folding), spoken NER ΔF1 & WER-recall correlation |
| `paper/` | Publication | LaTeX manuscript skeletons & verified BibTeX for **Paper 1** (`OpenBMM-NER`) and **Paper 2** (`BMM-SpokenNER`) |
| `tests/` | Verification | Automated pytest suite validating every core function |

## Key Forensic Findings (Verified Live via `make audit`)
- Entity counts in `arXiv:2009.06451v1` are **tokens, not spans** (`entities + others == tokens` exact).
- Trivial all-`OTHER` dummy baseline scores **91.96%** weighted F1 on Bhojpuri (`+4.77 pp` headroom for CRF headline `96.73%`).
- Across all 6 reported models (3 languages × 2 models), `H-mean(non-OTHER P, R)` exceeds reported non-`OTHER` F1 (`+0.66 pp` to `+3.59 pp`), ruling out micro-F1.
- Unweighted 22-class Macro-F1 drops to **43.94% / 21.30%** (Bhojpuri), **57.06% / 51.24%** (Maithili), and **66.51% / 63.39%** (Magahi) for CRF / LSTM-CNNs-CRF.
- Acknowledgements (p. 25) list **2** Bhojpuri, **1** Maithili, and **3** Magahi annotators — no NER IAA is reported.
- **HPLT v3.0 (CC0)** live-verified on 2026-12-28 includes all three languages: `bho_Deva` (`26.88M` tok), `mai_Deva` (`44.30M` tok), `mag_Deva` (`1.82M` tok).

## License
Code is licensed under **Apache-2.0**. Dataset splits carry upstream licenses documented in [`DATA_LICENSE.md`](DATA_LICENSE.md).
