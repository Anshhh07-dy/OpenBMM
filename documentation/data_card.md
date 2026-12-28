# Data Card — OpenBMM-NER (v1.0 Specification)

> **Status:** Schema, guidelines, loaders, and validation scripts complete; **gold human annotations are pending native-speaker annotation** (zero synthetic or model-generated labels are released as gold).

## Summary
- **Languages:** Bhojpuri (`bho_Deva`), Maithili (`mai_Deva`, targeting Indian Bihari varieties to complement Nepal-region `NepLRL-NER`), Magahi (`mag_Deva`), and Hindi (`hin_Deva`, Tier 1 parallel reference only).
- **Schema:** 8-class hierarchical BIO (`PER`, `LOC`, `ORG`, `FAC`, `DAT`, `NUM`, `CUL`, `BIO`) + `O`, deterministically projectable to CoNLL/HiNER-3, NepLRL-5, and coarse CLIA-3 (`ENAMEX`/`NUMEX`/`TIMEX`). Optional span `subtype` preserves compatibility with CLIA-22.
- **Target Composition:**
  - **Tier 1 (Parallel Eval-Only):** `1,000–2,009` 4-way aligned `FLORES+` sentences (`CC BY-SA 4.0`). Blind dual-annotated (`100%` overlap).
  - **Tier 2 (Native Web):** `4,000–6,000` combined BMM sentences (`HPLT v3.0` CC0, `FineWeb-2` ODC-BY, Wikipedia `bh/mai/mag` CC BY-SA 4.0; `>=25%` double-annotated).
  - **Spoken Overlay (`BMM-SpokenNER`):** `1,000–1,500` utterances/language referencing official `RESPIN-S1.0` and `VAANI` splits (`CC BY 4.0`).

## Quality & Bias Safeguards
- Separate reporting of **all-token** and **entity-only** Cohen's Kappa plus strict span-level pairwise F1.
- Release of anonymized annotator-level JSONLs alongside adjudicated gold files and weekly adjudication logs.
- Strictly excludes Project Varanasi (`CC BY-NC-SA 4.0`) and `WikiANN` (`unknown` license).
- Never uses unreviewed LLM predictions as gold labels.

## Licensing
See [`DATA_LICENSE.md`](../DATA_LICENSE.md) for split-level obligations (`CC BY-SA 4.0` for `FLORES+`/Wikipedia/composite releases; `CC BY 4.0` for spoken overlays and documentation; `Apache-2.0` for code).
