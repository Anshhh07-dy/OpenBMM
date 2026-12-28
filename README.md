# OpenBMM — Research Infrastructure for Bhojpuri, Maithili, and Magahi NER

Pre-experimental, reproducible research infrastructure reconstructing Mundotiya et al. (*arXiv:2009.06451v1*; *ACM TALLIP* 22(1), 2023, DOI `10.1145/3533428`).

> **Release Scope Notice (Code-Only Research Infrastructure):**  
> This repository is **not** a completed NER benchmark and contains **no gold human-annotated corpus or model benchmark claims**. All third-party text downloads and generated pilot packs are excluded from git (`datasets/pilot/pilot_v1_*/`, `datasets/*/*.jsonl`) to keep this code release cleanly **Apache-2.0**.

## OpenBMM Research Programme (Three Distinct Contributions, One Shared Infrastructure)

1. **Research 1 — `OpenBMM-NER`:** Open gold benchmark (4-way parallel `FLORES+` + native BMM & Indian Bihari Maithili splits), modern baselines, and cross-lingual transfer evaluation.
2. **Research 2 — Orthographic Robustness:** Linguistic variation (vowel length, substitutions, nasalization, fused enclitics, dialectal variants), subword fertility, and entity-boundary failures.
3. **Research 3 — `BMM-SpokenNER`:** ASR recognition errors (`RESPIN-S1.0` / `VAANI` via Whisper & E-Branchformer) and downstream information extraction degradation.

## Current Project Status

| Category | Status | Details |
| --- | --- | --- |
| **Verified software functionality** | Implemented & tested | Primary-source forensic verifier (`6/6` checks), 8-class schema validator/projector (`17` BIO tags), strict `seqeval`/nervaluate scorer, constrained BIO Viterbi decoder, entity-only & all-token Cohen's Kappa, paired bootstrap CIs & approximate randomization, 7-family Devanagari perturbation engine, Levenshtein ASR entity aligner, `pytest` suite (`tests/`), `compileall` clean across CPU & GPU scripts. |
| **Synthetic smoke-test results** | Pipeline check only | `python3 -m experiments.run_smoke_pipeline` runs Modules 1–6 on clearly labeled `SYNTHETIC_SMOKE_TEST_ONLY` Devanagari fixtures purely to verify interfaces. **Do not cite as empirical BMM results.** |
| **Live corpus sampling** | Implemented & verified | `datasets/native/open_corpus_sampler.py` and `datasets/pilot/generate_pilot_pack.py --live-bmm-pilot` sample real `HPLT v3.0` (`CC0-1.0`) and `Wikipedia` (`CC-BY-SA-4.0`) sentences into strictly separated directories with per-record provenance (`dataset_id`, `source_url`/`oldid`, `quality_bucket`, `license`, `language_verification_status: unverified_upstream_lid`). |
| **Pending human annotation** | **Not yet started** | Gold `OpenBMM-NER` corpus (`FLORES+` parallel + native BMM + spoken overlays), native-speaker language verification, adjudication logs, and native-speaker approval of orthographic perturbation rules. |
| **Pending model benchmarks** | **Not yet run** | 5-seed GPU runs for `LSTM-CNNs-CRF`, `mBERT`, `XLM-R`, `MuRIL`, `IndicBERTv2`, `Glot500-m`, `LAPT`, `LLM+LoRA`, cross-lingual transfer matrix, and `Whisper`/`E-Branchformer` spoken NER experiments. |

## Quick Start

```bash
pip install -r requirements.txt
# Optional GPU / Hugging Face / Whisper stack:
# pip install -r requirements-gpu.txt

make audit          # Verify Module 1 Mundotiya et al. (2020) Tables 1-8 forensics
make schema-check   # Validate 8-class <-> CLIA-22 <-> HiNER-3 <-> NepLRL-5 schema
make test           # Run pytest suite
make smoke          # Run synthetic CPU smoke pipeline (tooling check only)
make pilot-live     # Generate 450-sentence provenance-tracked pilot pack (gitignored)
```

## Key Verified Forensic Findings (`make audit`, `arXiv:2009.06451v1`)
- Entity counts in `arXiv:2009.06451v1` are **tokens, not spans** (`entities + others == tokens` exact).
- Trivial all-`OTHER` dummy baseline scores **91.96%** weighted F1 on Bhojpuri (`+4.77 pp` headroom for CRF headline `96.73%`).
- Across all 6 reported models (3 languages × 2 models), `H-mean(non-OTHER P, R)` exceeds reported non-`OTHER` F1 (`+0.66 pp` to `+3.59 pp`), ruling out micro-F1.
- Unweighted 22-class Macro-F1: **43.94% / 21.30%** (Bhojpuri), **57.06% / 51.24%** (Maithili), **66.51% / 63.39%** (Magahi) for CRF / LSTM-CNNs-CRF.
- Acknowledgements (p. 25) list **2** Bhojpuri, **1** Maithili, and **3** Magahi annotators — no NER IAA is reported.
- **HPLT v3.0 (`CC0-1.0`)** live-verified on `2026-12-28` covers all three languages: `bho_Deva` (`26.88M` tok), `mai_Deva` (`44.30M` tok), `mag_Deva` (`1.82M` tok).
- `SughamKharel/NepLRL-NER` (`CC BY 4.0`, ungated) and `prachuryyaIITG/SampurNER` (`MIT`, ungated) already cover Maithili; Bhojpuri and Magahi still lack open gold NER benchmarks.

## Repository Structure

| Path | Role |
| --- | --- |
| `documentation/` | Module 1 forensic audit, live Dec 2026 artifact audit, author outreach draft, data/model cards, programme venue strategy |
| `annotation/` | 8-class hierarchical schema, validator/projector, annotation guidelines, adjudication protocol, INCEpTION tagset |
| `datasets/` | `FLORES+` parallel loader, provenance-tracked `HPLT v3.0`/Wikipedia sampler, `RESPIN-S1.0`/`VAANI` manifest builder, converters, separated pilot generator |
| `evaluation/` | Strict span scorer, nervaluate taxonomy, constrained BIO Viterbi, entity macro-F1, all-token & entity-only Cohen's Kappa, paired bootstrap CIs & approximate randomization |
| `baselines/` | Historical 5-feature CRF, PyTorch `LSTM-CNNs-CRF`, unified HF transformer trainer (`mBERT`, `XLM-R`, `MuRIL`, `IndicBERTv2`, `Glot500-m`), LAPT MLM, zero-shot Hindi, LLM+LoRA |
| `robustness/` | 7-family Devanagari perturbation engine, BMM clitic fusion rules, native validation CSV exporter, safe `ORS` & paired `ΔF1`, subword fertility correlation |
| `configs/experiments/` & `experiments/` | Cross-lingual transfer YAML matrix, negative-transfer analyzer, forensic verifier, synthetic smoke pipeline |
| `speech/` | Whisper/E-Branchformer wrapper, Levenshtein entity aligner (with optional `fold_virama`), spoken NER `ΔF1` & WER-recall correlation |
| `paper/` | Held pre-experimental LaTeX manuscript skeletons (awaiting pilot & empirical results) |
| `tests/` | Automated `pytest` suite |

## License
Code in this repository is **Apache-2.0** ([LICENSE](LICENSE)). Third-party datasets carry separate upstream obligations — see [DATA_LICENSE.md](DATA_LICENSE.md). **Do not mix `CC0-1.0` (`HPLT v3.0`), `CC-BY-SA-4.0` (`FLORES+`/Wikipedia), and `CC BY-NC-SA 4.0` (Project Varanasi — excluded).**
