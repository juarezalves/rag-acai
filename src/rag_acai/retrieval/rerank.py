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


class DenseScoreGate:
    """Sem reranker: mantém a ordem da fusão RRF e usa a similaridade densa como relevância.

    Na medição em CPU, a ordem do RRF teve hit@k e MRR maiores que o reranker e custa zero.
    O que o reranker dava de graça era o score para abster fora do escopo; aqui esse papel
    fica com o cosseno entre a pergunta e o trecho, calibrado com `rag-acai medir`.
    """

    def rerank(
        self, query: str, docs: Sequence[ScoredDocument], top_n: int
    ) -> list[ScoredDocument]:
        return [
            ScoredDocument(d.document, float(d.document.metadata.get("dense_score", 0.0)))
            for d in docs[:top_n]
        ]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class FastEmbedReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        max_chars: int = 900,
        batch_size: int = 8,
        threads: int | None = None,
    ):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, threads=threads)
        self.max_chars = max_chars
        self._batch_size = batch_size

    def rerank(
        self, query: str, docs: Sequence[ScoredDocument], top_n: int
    ) -> list[ScoredDocument]:
        if not docs:
            return []
        # O começo do trecho já traz o título da seção e o assunto principal.
        texts = [d.document.page_content[: self.max_chars] for d in docs]
        logits = list(self._model.rerank(query, texts, batch_size=self._batch_size))
        scored = [ScoredDocument(d.document, sigmoid(s)) for d, s in zip(docs, logits, strict=True)]
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_n]
