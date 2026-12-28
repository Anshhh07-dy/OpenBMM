# OpenBMM Licensing Matrix

Code in this repository is licensed under **Apache-2.0**.
Because OpenBMM-NER aggregates text/audio from multiple third-party open sources, **annotations and redistributed splits carry source-specific license obligations**. Never merge incompatible licenses into a single unlabeled dump.

| Split / Source | Source URL / HF ID | Upstream License | Redistribution / Composite License | Gated? (Verified 2026-12-28) | Notes |
| --- | --- | --- | --- | --- | --- |
| Code, scripts, eval harness, perturbation rules | This repository | Apache-2.0 | Apache-2.0 | No | Clean-room code |
| Annotation guidelines & 8-class schema docs | This repository | CC BY 4.0 | CC BY 4.0 | No | Original documentation |
| **Tier 1 Parallel (`FLORES+`)** | `openlanguagedata/flores_plus` | CC BY-SA 4.0 | **CC BY-SA 4.0** (ShareAlike) | `auto` (terms acceptance) | `hin_Deva`, `bho_Deva`, `mai_Deva`, `mag_Deva` |
| **Tier 2 Native — HPLT v3.0** | `hplt-project.org/datasets/v3.0` | CC0 1.0 (Public Domain) | CC0 1.0 (or CC BY-SA 4.0 if bundled with SA splits) | No | Verified `bho_Deva` (26.88M tok), `mai_Deva` (44.30M tok), `mag_Deva` (1.82M tok) |
| **Tier 2 Native — FineWeb-2** | `HuggingFaceFW/fineweb-2` | ODC-BY | ODC-BY (attribute CommonCrawl/FineWeb-2) | No | Sparse for Magahi; strong for Bho/Mai |
| **Tier 2 Native — Wikipedia** | `bhwiki`, `maiwiki`, `magwiki` | CC BY-SA 4.0 | **CC BY-SA 4.0** (ShareAlike) | No | Live 2026-12-28 counts: bh 9,471; mai 14,408; mag 3,826 |
| **Spoken — RESPIN-S1.0** | `spiredatasets.ee.iisc.ac.in/respincorpus` | CC BY 4.0 | CC BY 4.0 (attribution required) | Check portal | Read dialectal speech (agriculture & finance) |
| **Spoken — VAANI** | `ARTPARK-IISc/Vaani` | CC BY 4.0 | CC BY 4.0 (attribution required) | `auto` (terms acceptance) | Spontaneous district speech |
| **Reference (NOT bundled) — HiNER** | `cfilt/HiNER-collapsed` | CC BY-SA 4.0 | External download only | No | Used for Hindi source transfer & zero-shot baselines |
| **Reference (NOT bundled) — SampurNER** | `prachuryyaIITG/SampurNER` | MIT | External download only | No | Silver projected Maithili (`mai`) |
| **Reference (NOT bundled) — FiNE-MiBBiC** | `prachuryyaIITG/FiNE-MiBBiC` | MIT | External download only | No | Silver projected Bhojpuri (`bho`, 159k sents, `bpy`/`hne`/`lus`; no `mag`); companion model `FiNE-MiBBiC_Bhojpuri_MuRIL` (MIT) |
| **Reference (NOT bundled) — NepLRL-NER** | `SughamKharel/NepLRL-NER` | CC BY 4.0 | External download only | No | Gold Nepal-region Maithili (`mai`) & Newari (`new`) |
| **EXCLUDED — Project Varanasi raw/POS** | `singhakr/Bhojpuri-Magahi-and-Maithili-Linguistic-Resources` | **CC BY-NC-SA 4.0** | Do NOT mix into clean-room release | No | Non-commercial restriction; reference only |
| **EXCLUDED — WikiANN (`bh`)** | `unimelb-nlp/wikiann` | `unknown` | Do NOT redistribute | No | Noisy silver 100/100/100; unclear license |

### Composite Release Rule
* Release **Tier 1 (FLORES+)**, **Tier 2 Wikipedia subset**, and any combined archive containing them under **CC BY-SA 4.0**.
* Release **HPLT-only** and **RESPIN/VAANI spoken annotation overlays** separately under **CC BY 4.0** (keeping audio pointer manifests rather than re-hosting upstream audio unless redistributing with attribution).
* Verify copyright/ToS of any native-language publication before adding it to Tier 2.
