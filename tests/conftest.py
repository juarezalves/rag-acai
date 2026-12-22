"""Dublês determinísticos para testar o pipeline sem baixar modelos nem chamar LLM.

O corpus abaixo é texto SINTÉTICO escrito para os testes. Não é citação dos
manuais da Embrapa e não deve ser usado como recomendação técnica.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_qdrant import SparseEmbeddings, SparseVector

from rag_acai.graph.build import RagDeps, build_graph
from rag_acai.retrieval.query_expansion import Glossary
from rag_acai.retrieval.store import HybridIndex, ScoredDocument, make_client

DIM = 256


def tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    words = re.findall(r"[a-z]{3,}", folded)
    return [w[:-1] if w.endswith("s") else w for w in words]  # "estipes" ~ "estipe"


def bucket(token: str, size: int = DIM) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % size


class HashEmbeddings(Embeddings):
    """Saco de palavras com hashing: parecido o bastante com embedding para testar."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for t in tokens(text):
            v[bucket(t)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class CountSparse(SparseEmbeddings):
    def _vec(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for t in tokens(text):
            i = bucket(t, 100_000)
            counts[i] = counts.get(i, 0.0) + 1.0
        if not counts:
            counts = {0: 0.0}
        return SparseVector(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._vec(text)


class OverlapReranker:
    """Score = fração das palavras da pergunta que aparecem no trecho."""

    def rerank(self, query, docs, top_n):
        q = set(tokens(query))
        scored = [
            ScoredDocument(
                d.document, len(q & set(tokens(d.document.page_content))) / max(len(q), 1)
            )
            for d in docs
        ]
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_n]


class CountingFakeLLM(FakeListChatModel):
    """LLM de mentira que devolve as respostas em ordem e conta as chamadas."""

    calls: int = 0

    def _call(self, *args, **kwargs):
        self.calls += 1
        return super()._call(*args, **kwargs)


def make_doc(source_id: str, page: int, section: str, text: str) -> Document:
    return Document(
        page_content=f"{section}\n{text}",
        metadata={
            "chunk_id": f"{source_id}:{page}:{abs(hash(text)) % 10**8}",
            "source_id": source_id,
            "title": f"Manual de teste {source_id}",
            "unit": "Unidade Teste",
            "year": 2020,
            "url": f"https://exemplo.invalid/{source_id}",
            "page": page,
            "section": section,
            "topics": [],
        },
    )


SYNTHETIC_CORPUS = [
    make_doc(
        "manual-manejo",
        3,
        "Desbaste da touceira",
        "No desbaste da touceira o produtor retira os estipes velhos, finos e tortos, "
        "deixando os mais vigorosos para produzir cachos.",
    ),
    make_doc(
        "manual-manejo",
        5,
        "Árvores no açaizal de várzea",
        "Algumas árvores de outras espécies devem ser mantidas no açaizal de várzea "
        "para proteger o solo e a biodiversidade.",
    ),
    make_doc(
        "manual-mudas",
        2,
        "Escolha das sementes",
        "As sementes para produzir mudas devem vir de frutos maduros de plantas "
        "produtivas e sadias.",
    ),
    make_doc(
        "manual-mudas",
        4,
        "Viveiro",
        "O viveiro de mudas precisa de sombreamento parcial e irrigação regular.",
    ),
    make_doc(
        "manual-colheita",
        7,
        "Ponto de colheita",
        "O cacho está no ponto de colheita quando os frutos ficam escuros e soltam "
        "facilmente da ráquis.",
    ),
]


@pytest.fixture
def glossary() -> Glossary:
    return Glossary([["touceira", "moita", "perfilhos"], ["estipe", "tronco", "pé de açaí"]])


@pytest.fixture
def index() -> HybridIndex:
    idx = HybridIndex(make_client(None, None, ":memory:"), "teste", HashEmbeddings(), CountSparse())
    idx.recreate(dense_dim=DIM)
    idx.add(SYNTHETIC_CORPUS)
    return idx


@pytest.fixture
def make_graph(index, glossary):
    def _make(responses: list[str], min_relevance: float = 0.3, max_rewrites: int = 1):
        llm = CountingFakeLLM(responses=responses)
        deps = RagDeps(
            index=index,
            reranker=OverlapReranker(),
            glossary=glossary,
            llm=llm,
            retrieve_k=10,
            rerank_top_n=3,
            min_relevance=min_relevance,
            max_rewrites=max_rewrites,
        )
        return build_graph(deps), llm

    return _make
