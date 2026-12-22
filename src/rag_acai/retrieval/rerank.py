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


class RerankerGate:
    """Reranker como porteiro: a ordem é a do RRF, o reranker só decide se responde.

    O cross-encoder pontua apenas os `gate_k` primeiros trechos do RRF. Se o melhor score
    passa do limiar, os `top_n` primeiros trechos do RRF vão para o LLM, na ordem do RRF;
    senão, nenhum vai e o grafo abstém. Todos recebem o mesmo score (o do porteiro), então
    o filtro de limiar do grafo deixa passar todos ou nenhum.

    Na medição em CPU, a ordem do RRF achou a fonte certa em mais perguntas que o reranker,
    e o cosseno denso não separou bem as perguntas fora do escopo. O reranker separou, mas
    reordenar 8 trechos custava ~2,9 s. Como o tempo cresce com o número de pares, pontuar
    1 ou 2 trechos custa uma fração disso.
    """

    def __init__(self, reranker: Reranker, gate_k: int = 2):
        self.reranker = reranker
        self.gate_k = gate_k

    def rerank(
        self, query: str, docs: Sequence[ScoredDocument], top_n: int
    ) -> list[ScoredDocument]:
        if not docs:
            return []
        judged = self.reranker.rerank(query, docs[: self.gate_k], self.gate_k)
        gate_score = max((d.score for d in judged), default=0.0)
        return [ScoredDocument(d.document, gate_score) for d in docs[:top_n]]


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
