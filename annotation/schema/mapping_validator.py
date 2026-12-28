"""Validate OpenBMM-NER schema integrity and provide label-projection helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


SCHEMA_PATH = Path(__file__).resolve().parent / "openbmm_schema_v1.json"

CLIA_22_EXPECTED = {
    "Artifact", "Disease", "Entertainment", "Facility", "Location",
    "Locomotive", "Material", "Organism", "Organization", "Person", "Plant",
    "Count", "Distance", "Money", "Quantity",
    "Date", "Day", "Month", "Period", "Special_Day", "Time", "Year",
}


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def bio_tagset(labels: Iterable[str]) -> list[str]:
    tags = ["O"]
    for lbl in labels:
        tags.append(f"B-{lbl}")
        tags.append(f"I-{lbl}")
    return tags


def project_bio_tags(tags: list[str], target: str = "conll_hiner_3", schema: dict | None = None) -> list[str]:
    """Project OpenBMM-8 BIO tags to `conll_hiner_3`, `clia_coarse`, or `neplrl_5`."""
    schema = schema or load_schema()
    mapping = {c["label"]: c[target] for c in schema["core_classes"]}
    out: list[str] = []
    for tag in tags:
        if tag == "O":
            out.append("O")
            continue
        prefix, _, entity = tag.partition("-")
        if prefix not in ("B", "I") or entity not in mapping:
            raise ValueError(f"Invalid BIO tag: {tag!r}")
        mapped = mapping[entity]
        out.append("O" if mapped == "O" else f"{prefix}-{mapped}")
    return out


def validate_schema(schema: dict | None = None) -> list[str]:
    schema = schema or load_schema()
    core = schema["core_classes"]
    labels = [c["label"] for c in core]
    assert len(labels) == 8, f"Expected 8 core classes, got {len(labels)}"
    assert len(set(labels)) == 8, "Duplicate core class labels"
    clia_map = schema["clia_22_to_openbmm_8"]
    assert set(clia_map.keys()) == CLIA_22_EXPECTED, (
        f"CLIA-22 coverage mismatch: missing={CLIA_22_EXPECTED - set(clia_map)}, "
        f"extra={set(clia_map) - CLIA_22_EXPECTED}"
    )
    assert set(clia_map.values()).issubset(set(labels)), "CLIA-22 maps to unknown core label"
    return bio_tagset(labels)


if __name__ == "__main__":
    tags = validate_schema()
    print(f"Schema valid! 8 core classes -> {len(tags)} BIO tags: {tags}")
