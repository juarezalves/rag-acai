"""Índice híbrido no Qdrant: vetor denso + BM25, fundidos por RRF no próprio Qdrant.

Escrevemos direto no qdrant-client (em vez do QdrantVectorStore) por dois motivos:
o vetor esparso precisa do modificador IDF para ser BM25 de verdade, e a consulta
esparsa recebe a pergunta expandida com o glossário enquanto a densa recebe a
pergunta original.
"""

from __future__ import annotations

import uuid
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings
from qdrant_client import QdrantClient, models

DENSE = "dense"
SPARSE = "sparse"


@dataclass
class ScoredDocument:
    document: Document
    score: float


def point_id(chunk_id: str) -> str:
    """Qdrant aceita UUID ou inteiro; derivamos um UUID estável do id do trecho."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class HybridIndex:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: Embeddings,
        sparse: SparseEmbeddings,
    ):
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse

    def recreate(self, dense_dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            # No modo embutido o índice de payload não tem efeito; no servidor acelera o filtro.
            warnings.simplefilter("ignore", UserWarning)
            self.client.create_payload_index(
                self.collection, "metadata.source_id", models.PayloadSchemaType.KEYWORD
            )

    def add(self, docs: Sequence[Document], batch_size: int = 64) -> int:
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            texts = [d.page_content for d in batch]
            dense_vectors = self.dense.embed_documents(texts)
            sparse_vectors = self.sparse.embed_documents(texts)
            points = [
                models.PointStruct(
                    id=point_id(doc.metadata["chunk_id"]),
                    vector={
                        DENSE: dv,
                        SPARSE: models.SparseVector(indices=sv.indices, values=sv.values),
                    },
                    payload={"page_content": doc.page_content, "metadata": doc.metadata},
                )
                for doc, dv, sv in zip(batch, dense_vectors, sparse_vectors, strict=True)
            ]
            self.client.upsert(self.collection, points=points)
        return len(docs)

    def count(self) -> int:
        return self.client.count(self.collection).count

    def search(
        self,
        query: str,
        sparse_query: str | None = None,
        k: int = 30,
        source_ids: Sequence[str] | None = None,
    ) -> list[ScoredDocument]:
        """Busca híbrida. `sparse_query` permite mandar a pergunta expandida só para o BM25."""
        dense_vec = self.dense.embed_query(query)
        sv = self.sparse.embed_query(sparse_query or query)
        query_filter = None
        if source_ids:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source_id", match=models.MatchAny(any=list(source_ids))
                    )
                ]
            )
        result = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense_vec, using=DENSE, limit=k, filter=query_filter),
                models.Prefetch(
                    query=models.SparseVector(indices=sv.indices, values=sv.values),
                    using=SPARSE,
                    limit=k,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
        return [
            ScoredDocument(
                Document(page_content=p.payload["page_content"], metadata=p.payload["metadata"]),
                p.score,
            )
            for p in result.points
        ]


def make_client(url: str | None, api_key: str | None, path: str | None) -> QdrantClient:
    """Servidor se houver URL; senão modo embutido (arquivo local, sem Docker)."""
    if url:
        return QdrantClient(url=url, api_key=api_key)
    if path in (None, ":memory:"):
        return QdrantClient(location=":memory:")
    return QdrantClient(path=path)
