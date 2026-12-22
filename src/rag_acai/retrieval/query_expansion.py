"""Expansão de consulta com o glossário de termos regionais.

O produtor escreve "quantos pés deixo na touceira?" e o manual fala em "estipes"
e "perfilhos". A busca vetorial pega parte disso, mas a busca por palavra-chave
só acha o trecho se a palavra aparecer. Acrescentar os sinônimos à consulta
esparsa resolve a maioria desses casos sem custo de LLM.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml


def _fold(text: str) -> str:
    """Minúsculas e sem acento, para casar 'Várzea' com 'varzea'."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


class Glossary:
    def __init__(self, groups: list[list[str]]):
        self.groups = [[t.strip() for t in g if t.strip()] for g in groups]
        self._patterns = [
            [re.compile(rf"\b{re.escape(_fold(term))}\b") for term in group]
            for group in self.groups
        ]

    @classmethod
    def from_yaml(cls, path: Path) -> Glossary:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(data.get("grupos", []))

    def synonyms_for(self, question: str) -> list[str]:
        """Sinônimos dos termos encontrados na pergunta, sem repetir o que já está nela."""
        folded = _fold(question)
        extra: list[str] = []
        for group, patterns in zip(self.groups, self._patterns, strict=True):
            if any(p.search(folded) for p in patterns):
                for term, pattern in zip(group, patterns, strict=True):
                    if not pattern.search(folded) and term not in extra:
                        extra.append(term)
        return extra

    def expand(self, question: str) -> str:
        extra = self.synonyms_for(question)
        return f"{question} {' '.join(extra)}" if extra else question
