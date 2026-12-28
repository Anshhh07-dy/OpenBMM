# OpenBMM Research Scope (Locked — v1.0)

Status: **Pre-experimental code infrastructure (`v0.1.0`)**.  
No further feature modules will be added until the 450-sentence human-annotated pilot passes its decision gate.

## 1. Three Connected, Separate Studies

| Paper | Research Question | Main Output | Dependency |
| --- | --- | --- | --- |
| **Paper 1: OpenBMM-NER** | Can we build a properly documented, independently annotated NER benchmark for Bhojpuri, Maithili, and Magahi? | Gold dataset, annotation methodology, IAA, baselines (`all-O`, CRF, modern encoders), cross-lingual transfer, and evaluation | **Foundation (active priority)** |
| **Paper 2: Orthographic Robustness** | How badly do spelling, morphology, tokenization, and orthographic variation affect NER? | Native-speaker-validated variation sets and robustness/fertility experiments | Held until Paper 1 corpus & splits are stable |
| **Paper 3: Spoken NER** | How do speech-recognition errors affect entity recognition in these languages? | Licensed audio/transcript corpus (`RESPIN-S1.0` / `VAANI`), ASR evaluation, and gold-vs-ASR spoken-NER results | Held until Paper 1 guidelines & Paper 3 audio/transcript permissions are finalized |

Do **not** draft or submit all three papers simultaneously. Paper 1 is the foundation.

## 2. Frozen Pilot Schema (`OpenBMM-NER v1.0.0`)

Eight core BIO entity classes (plus `O`):

`PER, LOC, ORG, FAC, DAT, NUM, CUL, BIO`

See [`annotation/schema/openbmm_schema_v1.json`](annotation/schema/openbmm_schema_v1.json) and [`annotation/guidelines/annotation_guidelines_v1.md`](annotation/guidelines/annotation_guidelines_v1.md).

**Change-control rule:** No label changes mid-annotation. Any proposed schema change requires (a) written justification from pilot error/disagreement evidence, (b) version bump, and (c) synchronized updates to the schema JSON, annotation guidelines, and conversion tools.

## 3. Explicitly Out of Scope (Current Milestone)
- Treating the 450-sentence pilot as a finished benchmark or reporting synthetic smoke outputs as empirical results.
- Reporting inter-annotator agreement before independent human annotations exist.
- Training 10+ model families or forcing large transformer runs on CPU-only hardware.
- Claiming exact replication of Mundotiya et al. (2023) without access to their original annotations and full paywalled journal tables.
- Redistributing Project Varanasi (`CC BY-NC-SA 4.0`) or `WikiANN` (`unknown` license), or committing third-party text into this Apache-2.0 code repository.
- Adding new feature modules or revising manuscript claims before pilot results exist.
