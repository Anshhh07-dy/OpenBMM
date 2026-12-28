# Model Card — OpenBMM-NER Baselines & Adapters

> **Status:** Training/evaluation code implemented and unit-tested (CRF smoke-tested on CPU); **all GPU transformer/BiLSTM-CRF/LAPT/LoRA benchmark checkpoints and empirical scores are `[PENDING]`** awaiting gold annotated splits and GPU execution.

## Model Matrix
| Model | Identifier / Spec | Purpose |
| --- | --- | --- |
| Historical CRF | `baselines/crf/train_crf.py` | Reproduces Mundotiya et al. §6.1 5-feature CRF + constrained BIO check |
| Historical LSTM-CNNs-CRF | `baselines/bilstm_crf/train_bilstm_crf.py` | Reproduces Ma & Hovy / Table 5 dims + optional pretrained word vectors |
| mBERT | `bert-base-multilingual-cased` | Multilingual baseline |
| XLM-R | `xlm-roberta-base` / `xlm-roberta-large` | Strong multilingual baseline |
| MuRIL | `google/muril-base-cased` | Indic-focused baseline |
| IndicBERTv2 | `ai4bharat/IndicBERTv2-MLM-only` | Indic-focused baseline (278M params) |
| Glot500-m | `cis-lmu/glot500-base` | Low-resource multilingual baseline |
| LLM + LoRA | `baselines/llm_lora/train_lora_ner.py` | Parameter-efficient causal LLM adaptation |

## Evaluation Protocol
- Minimum **5 random seeds** per primary experiment (`42, 43, 44, 45, 46`).
- Primary metrics: **strict entity-span micro-F1**, **entity-only unweighted macro-F1** (all gold classes + `N >= 20` supported subset), **exact boundary accuracy**, **constrained vs. unconstrained BIO decoding**, and **paired bootstrap 95% CIs**.
- Legacy comparison: token-level support-weighted F1 (with/without `OTHER`) and trivial all-`OTHER` dummy baseline.

## Known Limitations
- Low-resource Devanagari tokenization increases subword fertility relative to Hindi/English, potentially degrading boundary precision on fused enclitics.
- Models fine-tuned on read speech (`RESPIN-S1.0`) may degrade on spontaneous dialect speech (`VAANI`).
