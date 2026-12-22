"""Formatação do contexto numerado e validação das citações da resposta."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel

from rag_acai.retrieval.store import ScoredDocument

CITATION = re.compile(r"\[(\d+)\]")
ABSTAIN_TOKEN = "NAO_SEI"


class Citation(BaseModel):
    number: int
    source_id: str
    title: str
    unit: str
    year: int | None
    page: int
    section: str
    url: str
    excerpt: str


def format_context(docs: Sequence[ScoredDocument]) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        m = d.document.metadata
        header = f"[{i}] {m['title']} ({m['unit']}, {m.get('year') or 's.d.'}), p. {m['page']}"
        parts.append(f"{header}\n{d.document.page_content}")
    return "\n\n".join(parts)


def is_abstention(answer: str) -> bool:
    return ABSTAIN_TOKEN in answer.upper().replace("Ã", "A")


def validate_citations(answer: str, docs: Sequence[ScoredDocument]) -> tuple[str, list[Citation]]:
    """Remove marcadores que não apontam para um trecho real e devolve as citações usadas.

    Um modelo pode citar [7] quando só recebeu 5 trechos. Esse marcador é apagado
    em vez de virar uma fonte inventada.
    """
    used: list[int] = []

    def keep_or_drop(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= len(docs):
            if n not in used:
                used.append(n)
            return match.group(0)
        return ""

    cleaned = CITATION.sub(keep_or_drop, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    citations = []
    for n in sorted(used):
        m = docs[n - 1].document.metadata
        text = docs[n - 1].document.page_content
        citations.append(
            Citation(
                number=n,
                source_id=m["source_id"],
                title=m["title"],
                unit=m["unit"],
                year=m.get("year"),
                page=m["page"],
                section=m.get("section", ""),
                url=m["url"],
                excerpt=text[:280],
            )
        )
    return cleaned, citations
