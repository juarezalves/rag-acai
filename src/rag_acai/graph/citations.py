"""Formatação do contexto numerado e validação das citações da resposta."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel

from rag_acai.retrieval.store import ScoredDocument

# [3], [1, 2], [1-3] e [1–3]. Um grupo vira uma lista de números.
CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
# Fim de frase (pontuação seguida de espaço) ou quebra de linha. O separador fica na lista
# para a resposta voltar com a mesma forma (listas, parágrafos).
_SENTENCE_SPLIT = re.compile(r"((?<=[.!?])[ \t]+|\n)")
_MAX_RANGE = 20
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


def _expand(group: str) -> list[int]:
    """'1, 2' -> [1, 2]; '1-3' -> [1, 2, 3]. Um intervalo absurdo vale só pelas pontas."""
    numbers: list[int] = []
    for part in group.split(","):
        bounds = [int(x) for x in re.split(r"\s*[-–]\s*", part.strip())]
        lo, hi = bounds[0], bounds[-1]
        if len(bounds) == 2 and lo <= hi and hi - lo <= _MAX_RANGE:
            numbers.extend(range(lo, hi + 1))
        else:
            numbers.extend(bounds)
    return numbers


def validate_citations(answer: str, docs: Sequence[ScoredDocument]) -> tuple[str, list[Citation]]:
    """Tira da resposta toda frase que cita um trecho que não existe e devolve as citações usadas.

    Um modelo pode citar [7] quando só recebeu 5 trechos. Apagar só o marcador deixaria a
    frase no ar, sem fonte, como se viesse do manual. Então a frase inteira sai. As frases
    que ficam têm os marcadores reescritos como [1][2], para o leitor ver sempre o mesmo
    formato. Se nada sobrar, a resposta não tem citação válida e o grafo recusa.
    """
    used: list[int] = []
    pieces = _SENTENCE_SPLIT.split(answer)
    kept: list[str] = []
    for i in range(0, len(pieces), 2):
        sentence = pieces[i]
        separator = pieces[i + 1] if i + 1 < len(pieces) else ""
        groups = [_expand(m.group(1)) for m in CITATION.finditer(sentence)]
        if any(not 1 <= n <= len(docs) for g in groups for n in g):
            continue
        for g in groups:
            for n in g:
                if n not in used:
                    used.append(n)
        sentence = CITATION.sub(lambda m: "".join(f"[{n}]" for n in _expand(m.group(1))), sentence)
        kept.append(sentence + separator)

    cleaned = "".join(kept)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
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
