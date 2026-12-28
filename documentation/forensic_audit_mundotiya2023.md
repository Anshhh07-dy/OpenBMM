# Module 1 — Primary-Source Forensic Reproducibility Audit of Mundotiya et al. (2020/2023)

**Primary sources inspected directly (2026-12-28):**
- Preprint: `arXiv:2009.06451v1` (14 Sep 2020, 34 pages) — extracted Tables 1–8, Section 3 linguistic examples, Section 6 hyperparameters, Section 8 conclusion, and Acknowledgements (p. 25).
- Companion corpus paper: `arXiv:2004.13945` (ACM TALLIP 20(6), 2021, 36 pages) — corpus provenance (`pAwI`, `axrXaga`, Magahi blogs) and POS/chunking Cohen's Kappa (`0.92`, `0.64`, `0.74`).
- Published journal version: `ACM TALLIP Vol. 22, Issue 1, Jan 2023, DOI: 10.1145/3533428` (20 pages, paywalled). Indexed metadata/abstract confirms identical monolingual headline F1 scores and adds a cross-lingual `LSTM-CNNs-CRF` training claim (outperforming CRF for Bhojpuri and Maithili). **Do not claim exact table parity with the 20-page ACM TALLIP PDF until obtained via institutional access or author reply.**

Reproduce every number below with:
```bash
python3 experiments/forensic_reverify.py
```
Outputs are saved to `documentation/forensic_metrics_verified.json`.

---

## 1. Corpus Accounting & Split Anomalies (Tables 1–4)

| Metric | Bhojpuri | Maithili | Magahi | Forensic Note |
| --- | ---: | ---: | ---: | --- |
| Sentences (T1 / T4 sum) | 16,492 / 16,492 | 9,815 / 9,815 | 5,320 / 5,321 | **1-sentence discrepancy** in Magahi T4 |
| Tokens | 228,373 | 157,468 | 56,190 | `entities + others == tokens` exact |
| Types (T1 == T4 train+test sum) | 32,091 | 23,338 | 10,175 | **Anomaly:** `train_types + test_types == total_types` exactly (suggests disjoint/unseen counting in T4) |
| Entity tokens (%) | 12,351 (5.41%) | 19,809 (12.58%) | 7,152 (12.73%) | T1 `#Entities` == T2 sum == T3 sum → **tokens, not spans** |
| `OTHER` tokens (%) | 216,022 (94.59%) | 137,659 (87.42%) | 49,038 (87.27%) | Severe majority-class imbalance |
| `Person` share of entity tokens | 58.65% | 32.62% | 43.97% | `Person` dominates Bhojpuri entity mass |
| Mean tokens/sentence | 13.85 | 16.04 | 10.56 | Shortest in Magahi (blogs included) |
| Train sentences (%) | 11,544 (70.00%) | 7,849 (79.97%) | 4,256 (79.98%) | **Prose vs. table mismatch:** §6 claims "80-20" for all, yet Bhojpuri is **70/30** |
| Held-out dev split | None listed | None listed | None listed | §7 (p. 21) calls test output "validation data" |
| Test OOV (%) | 25.50% | 27.94% | 22.34% | High OOV hurts scratch word embeddings |
| Tags with `<50` / `<100` tokens | 4 / 7 | 3 / 5 | 9 / 12 | Magahi `Special_Day = 1`, `Distance = 2`, `Date = 5` |
| **NER annotators (p. 25 Ack.)** | **2** | **1** | **3** | **Maithili had only 1 credited annotator** → IAA impossible without uncredited annotator |
| NER IAA reported? | No | No | No | Only companion POS/chunking (`arXiv:2004.13945`) reports Cohen's Kappa |

### Split-Design Flaw
Section 6 enforced that *every entity tag appear at least once in the test split*. Because Magahi has only `1` `Special_Day` token and `2` `Distance` tokens total, forcing `>=1` test instance leaves **0 training tokens for `Special_Day`** and at most `1` for `Distance`.

---

## 2. Headline Metric Inflation & Unweighted 22-Class Macro Collapse (Tables 6–8)

*(Values computed directly from `arXiv:2009.06451v1` Tables 6, 7, and 8 via `experiments/forensic_reverify.py`.)*

| Language | Model | Incl.-`OTHER` F1 (Abstract) | All-`OTHER` Dummy wF1 | Headroom vs. Dummy | Non-`OTHER` Reported F1 (§8 Concl.) | H-mean(Non-O P, R) | H-mean Gap | 22-Class Macro P / R / F1 | Zero-F1 Tags | `<50%` F1 Tags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bhojpuri** | CRF | 96.73% | 91.96% | +4.77 pp | 70.56% | 73.06% | +2.50 pp | 80.18 / 32.62 / **43.94%** | 1/22 | 15/22 |
| **Bhojpuri** | LSTM-CNNs-CRF | 96.25% | 91.96% | +4.29 pp | 61.41% | 65.00% | +3.59 pp | 56.57 / 14.59 / **21.30%** | 7/22 | 20/22 |
| **Maithili** | CRF | 93.33% | 81.55% | +11.78 pp | 73.19% | 74.53% | +1.34 pp | 82.55 / 46.43 / **57.06%** | 1/22 | 8/22 |
| **Maithili** | LSTM-CNNs-CRF | 93.33% | 81.55% | +11.78 pp | 71.38% | 72.98% | +1.60 pp | 80.88 / 41.43 / **51.24%** | 2/22 | 9/22 |
| **Magahi** | CRF | 95.04% | 81.34% | +13.70 pp | 84.18% | 84.85% | +0.67 pp | 84.49 / 56.41 / **66.51%** | 3/22 | 4/22 |
| **Magahi** | LSTM-CNNs-CRF | 95.44% | 81.34% | +14.10 pp | 86.39% | 87.05% | +0.66 pp | 79.96 / 54.77 / **63.39%** | 4/22 | 5/22 |

**Zero-F1 tags (`F1 == 0.00%`):**
- **Bhojpuri CRF (1):** `Special_Day`
- **Bhojpuri DL (7):** `Day`, `Disease`, `Distance`, `Month`, `Organization`, `Special_Day`, `Year`
- **Maithili CRF (1):** `Disease`
- **Maithili DL (2):** `Disease`, `Distance`
- **Magahi CRF (3):** `Disease`, `Distance`, `Special_Day`
- **Magahi DL (4):** `Date`, `Disease`, `Distance`, `Special_Day`

**Key mathematical finding:** Across **all 6 model-language pairs**, `H-mean(reported non-OTHER P, R)` strictly exceeds `reported non-OTHER F1` (`+0.66 pp` to `+3.59 pp`), ruling out micro-averaged F1 and confirming support-weighted averaging of per-class token F1s (consistent with `sklearn.metrics.classification_report` / `sklearn-crfsuite`'s `flat_classification_report`). Crucially, **§8 Conclusion** explicitly quotes the non-`OTHER` weighted scores (`70.56/61.41`, `73.19/71.38`, `84.18/86.39`), while the **abstract** quotes the `including OTHER` figures (`96.73/96.25`, `93.33/93.33`, `95.04/95.44`).

---

## 3. Baseline Implementation Audit & Illegal BIO Transitions

- **CRF (`sklearn-crfsuite`, L-BFGS, max_iter=100, 3-fold random search CV, 50 iters):**
  - 5 feature families: current word, neighbors `±2`, prefixes/suffixes up to length 3 (current word only), digit flags (current + neighbors), BOS/EOS. No POS, chunks, or gazetteers.
  - `(C1, C2)`: Bhojpuri `(0.481, 0.003)`, Maithili `(0.440, 0.018)`, Magahi `(0.178, 0.006)`.
- **LSTM-CNNs-CRF (Ma & Hovy 2016):**
  - 4 char CNN layers, 200-unit word BiLSTM, batch 20, epochs 20, SGD (`lr=0.015`, decay `0.05`), dropout `0.5`, L2 `1e-8`.
  - Language-specific `(word_emb, char_emb, char_hidden)`: Bhojpuri `(100, 20, 25)`, Maithili `(200, 20, 50)`, Magahi `(100, 30, 50)` — tuned without a separate reported dev split! No external pretrained embeddings (fastText/word2vec).
- **Illegal BIO transitions reported verbatim in §7 (p. 21):**
  - Bhojpuri worst CRF transitions include `B-Count -> I-Person` (mismatched `B-X -> I-Y`).
  - Maithili worst CRF transitions include `B-Location -> I-Person`.
- **Single-seed point estimates:** No standard deviations, CIs, or statistical significance tests.

---

## 4. Live Artifact & Landscape Verification (2026-12-28)

Full JSON snapshot: `documentation/artifact_availability_audit.json`.

- **Original BMM NER data released publicly?** **No.**
  - `singhakr/Bhojpuri-Magahi-and-Maithili-Linguistic-Resources` (`CC BY-NC-SA 4.0`, last pushed `2023-11-24`): morphological paradigms, lexicon, POS-tagged, chunked (no chunked for Magahi) — **no NER data**.
  - `AI4Bharat/indicnlp_catalog` Issue #55 (`"NER data for Bhojpuri, Maithili and Magahi"`, opened `2020-09-21`): **still open, 0 comments** after 6+ years.
- **Post-2023 Indic NER shifts that MUST be cited:**
  - `SampurNER` (AAAI 2026, `prachuryyaIITG/SampurNER`, `MIT`, ungated): distant-supervision silver projection for all 22 scheduled Indian languages, including Maithili (`108,826` train sentences / `256,701` entities).
  - `NepLRL-NER` (`SughamKharel/NepLRL-NER`, `CC BY 4.0`, ungated, last updated `2026-11-26`): gold Nepal-region Maithili (`fewshot` + `test` + annotator-level files!).
  - `NERBench-Chhattisgarh` (Mundotiya, SIGIR 2026, `Rajesh-NLP/NER-Chhattisgarh`, `Apache-2.0`, pushed `2026-02-16`): 7 Central Indian languages, LoRA + Chhattisgarhi-Pivot Adaptive Pre-training (`CPAP`) across mBERT/XLM-R/IndicBERT. *(Note: SIGIR abstract describes a "nature-centric ontology of 22 entity types" — verify exact mapping vs. CLIA Phase-II against camera-ready paper.)*
  - `RESPIN-S1.0` (NeurIPS 2025 Datasets & Benchmarks, `spiredatasets.ee.iisc.ac.in/respincorpus`, `CC BY 4.0`): read dialectal speech in agriculture/finance covering Bhojpuri, Maithili, and Magahi.
- **HPLT v3.0 CC0 corpus sizes (live-extracted `2026-12-28`, updating prior uncertainty on Maithili):**
  - `bho_Deva`: `32,789` docs, `473,383` segments, **`26,876,786` tokens** (`48.7 MB` compressed)
  - `mai_Deva`: `28,873` docs, `865,082` segments, **`44,300,104` tokens** (`70.6 MB` compressed)
  - `mag_Deva`: `513` docs, `75,605` segments, **`1,822,923` tokens** (`2.4 MB` compressed)
- **Wikipedia live article counts (`2026-12-28`):** `bhwiki` `9,471`, `maiwiki` `14,408`, `magwiki` `3,826`.
