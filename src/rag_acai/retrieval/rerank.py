"""Reranker cross-encoder. Recebe os ~30 candidatos da busca híbrida e escolhe os melhores.

O score sai normalizado para 0..1 (sigmoide do logit), o que deixa o limiar de
"achei fonte suficiente" fácil de entender e de calibrar.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from rag_acai.retrieval.store import ScoredDocument


class Reranker(Protocol):
    def rerank(
        self, query: str, docs: Sequence[ScoredDocument], top_n: int
    ) -> list[ScoredDocument]: ...


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class FastEmbedReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def rerank(
        self, query: str, docs: Sequence[ScoredDocument], top_n: int
    ) -> list[ScoredDocument]:
        if not docs:
            return []
        logits = list(self._model.rerank(query, [d.document.page_content for d in docs]))
        scored = [ScoredDocument(d.document, sigmoid(s)) for d, s in zip(docs, logits, strict=True)]
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_n]
