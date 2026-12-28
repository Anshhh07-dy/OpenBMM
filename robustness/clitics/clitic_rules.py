"""Bhojpuri, Maithili, and Magahi enclitic & case-suffix fusion rules.

Grounded in Mundotiya et al. (arXiv:2009.06451v1) §3.1 examples:
  - surenxaravo ('Surendra too') -> -वो
  - sonalo      ('Sonal too')    -> -ओ / -लो
  - SakunwaloM  ('Shakuntala too') -> -ओ / -लोँ
  - mEWilIka    ("Maithili's")   -> -क (Maithili genitive)
  - paTanAmeM   ('in Patna')     -> -में / -म (locative fusion)

IMPORTANT: Generated forms are candidate stress-test stimuli and MUST be approved
by native speakers before inclusion in final paper benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CliticRule:
    rule_id: str
    langs: tuple[str, ...]
    applies_to_labels: tuple[str, ...]
    suffix: str
    gloss: str


CLITIC_RULES: tuple[CliticRule, ...] = (
    CliticRule("bho_emph_vo", ("bho_Deva",), ("PER", "LOC"), "वो", "emphatic 'too/also' after vowel/stem"),
    CliticRule("bho_emph_o",  ("bho_Deva", "mag_Deva"), ("PER", "LOC"), "ओ", "emphatic 'too/also'"),
    CliticRule("bho_emph_lo", ("bho_Deva", "mag_Deva"), ("PER",), "लो", "colloquial emphatic"),
    CliticRule("mai_gen_k",   ("mai_Deva",), ("PER", "LOC", "ORG"), "क", "Maithili fused genitive"),
    CliticRule("mai_gen_ke",  ("mai_Deva", "bho_Deva", "mag_Deva"), ("PER", "LOC", "ORG"), "के", "fused oblique/genitive"),
    CliticRule("bmm_loc_men", ("bho_Deva", "mai_Deva", "mag_Deva"), ("LOC", "FAC"), "में", "fused locative postposition"),
)


def attach_clitic_to_token(token: str, suffix: str) -> str:
    """Attach Devanagari clitic/suffix directly to an entity surface token."""
    if not token or token.endswith(suffix):
        return token
    # Avoid duplicating trailing virama when fusing consonant-initial suffix
    if token.endswith("\u094d"):
        return token[:-1] + suffix
    return token + suffix


def fuse_detached_postposition(tokens: list[str], ner_tags: list[str], postpositions: tuple[str, ...] = ("के", "में", "पर", "से", "क")) -> tuple[list[str], list[str], list[dict]]:
    """Fuse an immediately following detached postposition onto the final token of an entity span.

    Returns (new_tokens, new_tags, edits) preserving exact BIO label identity of the entity.
    """
    new_tokens: list[str] = []
    new_tags: list[str] = []
    edits: list[dict] = []
    i = 0
    while i < len(tokens):
        tok, tag = tokens[i], ner_tags[i]
        if (
            tag != "O"
            and i + 1 < len(tokens)
            and ner_tags[i + 1] == "O"
            and tokens[i + 1] in postpositions
        ):
            fused = attach_clitic_to_token(tok, tokens[i + 1])
            edits.append({
                "rule": "fuse_postposition",
                "orig": f"{tok} {tokens[i + 1]}",
                "perturbed": fused,
                "label": tag[2:],
                "approved": None,
            })
            new_tokens.append(fused)
            new_tags.append(tag)
            i += 2
            continue
        new_tokens.append(tok)
        new_tags.append(tag)
        i += 1
    return new_tokens, new_tags, edits
