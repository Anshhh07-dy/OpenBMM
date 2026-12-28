from pathlib import Path
import tempfile

from annotation.schema.mapping_validator import project_bio_tags, validate_schema
from baselines.llm_lora.train_lora_ner import spans_json_to_bio
from datasets.annotations.format_converters import (
    bio_to_spans,
    devanagari_char_ratio,
    read_conll,
    spans_to_bio,
    tokenize_devanagari,
    write_conll,
)
from datasets.native.open_corpus_sampler import filter_and_dedup
from datasets.parallel.sample_flores_loader import build_parallel_records


def test_schema_and_projections():
    bio_tags = validate_schema()
    assert len(bio_tags) == 17
    src = ["B-PER", "I-PER", "B-FAC", "B-CUL", "B-DAT", "B-NUM", "B-BIO", "O"]
    assert project_bio_tags(src, "conll_hiner_3") == ["B-PER", "I-PER", "O", "O", "O", "O", "O", "O"]
    assert project_bio_tags(src, "neplrl_5") == ["B-PER", "I-PER", "O", "B-EVT", "B-DAT", "O", "O", "O"]
    assert project_bio_tags(src, "clia_coarse") == [
        "B-ENAMEX", "I-ENAMEX", "B-ENAMEX", "B-TIMEX", "B-TIMEX", "B-NUMEX", "B-ENAMEX", "O"
    ]


def test_converters_roundtrip_and_devanagari_tokenizer():
    toks = tokenize_devanagari("सुरेन्द्र पटना में रहतारे।")
    assert toks == ["सुरेन्द्र", "पटना", "में", "रहतारे", "।"]
    assert devanagari_char_ratio("पटना में रहतारे।") > 0.9
    tags = ["B-PER", "B-LOC", "O", "O", "O"]
    spans = bio_to_spans(tags, toks)
    assert spans_to_bio(len(toks), spans) == tags

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.conll"
        write_conll(p, [{"id": "s1", "lang": "bho_Deva", "tokens": toks, "ner_tags": tags}])
        reloaded = read_conll(p, "bho_Deva")
        assert reloaded[0]["id"] == "s1"
        assert reloaded[0]["ner_tags"] == tags


def test_parallel_and_native_filters_and_lora_parser():
    recs = build_parallel_records(
        {"hin_Deva": ["राम पटना गए ।"], "bho_Deva": ["राम पटना गइले ।"], "mai_Deva": ["राम पटना गेलाह ।"], "mag_Deva": ["राम पटना गेला ।"]},
        split="devtest",
    )
    assert len(recs) == 4 and all(r["blind_gold_required"] for r in recs)

    filtered = filter_and_dedup(
        ["hello world english noise sentence here.", "सुरेन्द्र पटना स्टेशन से दिल्ली गइले।", "सुरेन्द्र पटना स्टेशन से दिल्ली गइले।"],
        lang="bho_Deva", source="wiki", license_id="CC-BY-SA-4.0", min_tokens=4,
    )
    assert len(filtered) == 1  # English dropped, duplicate removed
    rec = filtered[0]
    for key in ("dataset_id", "license", "retrieved_at", "deva_char_ratio", "language_verification_status"):
        assert key in rec
    assert rec["language_verification_status"] == "unverified_upstream_lid"
    assert tokenize_devanagari("“सत्य।”") == ["“", "सत्य", "।", "”"]

    bio, ok = spans_json_to_bio(["राम", "पटना", "गइले"], '```json\n[{"text": "राम", "label": "PER"}, {"text": "पटना", "label": "LOC"}]\n```')
    assert ok and bio == ["B-PER", "B-LOC", "O"]
