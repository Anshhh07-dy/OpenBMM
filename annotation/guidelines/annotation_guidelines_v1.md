# OpenBMM-NER Annotation Guidelines (v1.0)

**Languages:** Bhojpuri (`bho_Deva`), Maithili (`mai_Deva` — targeting Indian Bihari varieties to complement Nepal-region `NepLRL-NER`), Magahi (`mag_Deva`), and Hindi (`hin_Deva`, parallel Tier 1 reference only).  
**Tagset:** 8-class hierarchical BIO (`PER`, `LOC`, `ORG`, `FAC`, `DAT`, `NUM`, `CUL`, `BIO`) + `O` (`17` BIO tags). Optional span-level `subtype` preserves backward compatibility with CLIA Phase-II 22 classes (see `annotation/schema/openbmm_schema_v1.json`).

---

## 1. Core Principles (Anti-Bias Protocol)
1. **Blind diagnostic slice:** Tier 1 (`FLORES+`) evaluation sentences **must be annotated blind (zero model pre-annotations)** by two independent native annotators. Never pre-seed test splits with `HiNER-XLM-R` or `IndicNER`.
2. **Assisted training slice (optional):** Native Tier 2 training data may be pre-seeded in INCEpTION only if logged in the release manifest (`preseeded: true, preseed_model: ...`), with `>=25%` double-annotation and an unassisted calibration audit sample.
3. **Do not treat LLM output as gold.** Every gold span requires human native-speaker confirmation.

## 2. Span Boundary Rules for Devanagari BMM Morphology
1. **Fused enclitics & case suffixes (critical!):**
   - In BMM, emphatic particles (`-ओ/-वो/-लो`, "too/even") and case markers (`-क/-के`, genitive/dative; `-म`, locative) frequently fuse directly onto entity stems (e.g., *सुरेन्द्रवो* `surenxaravo` "Surendra too", *सोनलो* `sonalo` "Sonal too", *मैथिलीक* `mEWilIka` "Maithili's", *पटनामें* `paTanAmeM` "in Patna").
   - **Rule (token-level BIO):** Tag the **full whitespace-delimited surface token** as `B-PER` / `B-LOC` in the primary BIO file so standard whitespace-tokenized `seqeval` stays aligned without forcing destructive retokenization. **Additionally**, record character-level `stem_end` offset in JSONL metadata when an enclitic/postposition is fused, enabling both strict surface-token evaluation *and* stem-only diagnostic evaluation.
2. **Detached postpositions:** Exclude detached postpositions (`के`, `में`, `से`, `को`, `पर`, `का`, `की`) from the entity span (`[B-LOC पटना] [O में]`).
3. **Titles & honorifics:** Exclude generic prefixes (`श्री`, `श्रीमती`, `डॉ.`, `पंडित`, `बाबू`, `जी`) unless fused in a fixed conventional proper name or deity epithet (`महात्मा गांधी` → `B-PER I-PER` when referring conventionally to Gandhi).
4. **Punctuation:** Separate danda (`।`), commas, quotes, and brackets cleanly during tokenization; exclude trailing punctuation from spans.

## 3. Orthographic Variation & Non-Standard Spellings
Never "normalize" or "correct" Devanagari spelling during annotation. Annotate the entity according to its **intended referent in context** regardless of:
- Vowel-length shifts (`ि/ी`, `ु/ू`),
- `व/ब` or `श/ष/स` substitutions (e.g., *सरस्वतीया / सुरसविया / सारोसविया*),
- Nasalization shifts or drops (`ँ/ं`),
- Colloquial/regional lexical forms.
Flag non-standard entity spellings with `"orth_variant": true` in JSONL metadata so Module 4 can analyze natural vs. synthetic perturbations.

## 4. Disambiguation Rules (Addressing Mundotiya et al. §3.2)
- **Common vs. proper noun homographs:** Tag *चुनरी* (`cunarI`), *घाघरा* (`GAGarA`), *किसलय* (`kisalaya`), *दंडक* (`xaNdaka`) as `PER` / `LOC` **only** when used as proper names in context, and `O` when common nouns (cloth, bud, etc.).
- **Person vs. Month/Season:** *कार्तिक/कातिक*, *सावन*, *बसंत*, *हेमंत*, *शिशिर* → `PER` when naming a person, `DAT` when naming a calendar month/season.
- **Person vs. Location/Company:** *वैद्यनाथ*, *केदारनाथ*, *सूर्या*, *विमला*, *ग्वालियर* → resolve strictly by syntactic/semantic role (destination/place → `LOC`; employer/brand/maker → `ORG`; individual → `PER`).
- **Compound names:** *रामकिशन* (`rAmakiSana`), *हरिमोहन* (`harimohana`) → single `B-PER` token unless explicitly split by space.
- **Festival vs. Date:** Named cultural festivals (*छठ*, *होली*, *सामा-चकेवा*, *मकर संक्रांति*, *जितिया*) → `CUL` (not `DAT`); explicit calendar dates (*१४ जनवरी २०२५*) → `DAT`.
- **Agriculture/finance entities (RESPIN):** Crop species/varieties & livestock diseases (*धान*, *गेहूं* only when specific named cultivars/scientific taxa; *खुरपका*, *ब्लाइट*, *पाला* disease mentions) → `BIO`; prices/subsidies (*₹२,०००*, *५०० रुपया*) → `NUM`; quantities/distances (*५ किलो*, *१० एकड़*, *३ किलोमीटर*) → `NUM`.
- **Code-mixing:** Tag Hindi/English embedded named entities identically (`B-ORG बिहार सरकार`, `B-ORG SBI`). Record `"code_mixed": true` if clearly Hindi/English-matrix.

## 5. Minimum Quality Thresholds
- Pilot batch: `100–200` sentences per BMM language (`2` native annotators each).
- Target before scaling: **Entity-only Cohen's Kappa `>= 0.70`** and **strict pairwise span F1 `>= 0.75`** (report both **all-token** and **entity-only** Kappa, following Naamapadam's convention — never hide behind inflated all-token Kappa!).
- Document every borderline case resolved during weekly adjudication in `adjudication_log.jsonl`.
