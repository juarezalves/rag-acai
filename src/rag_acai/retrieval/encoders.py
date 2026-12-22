"""Codificadores locais (ONNX via fastembed): denso multilíngue e BM25 em português.

Rodam em CPU e não precisam de chave de API. Os modelos são baixados do
Hugging Face na primeira execução e ficam em cache.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector


class FastEmbedDense(Embeddings):
    """Embeddings densos. Modelos E5 exigem os prefixos 'query:' e 'passage:'."""

    def __init__(self, model_name: str, batch_size: int = 32, threads: int | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name, threads=threads)
        self._batch_size = batch_size
        self._e5 = "e5" in model_name.lower()

    def _prefix(self, kind: str, text: str) -> str:
        return f"{kind}: {text}" if self._e5 else text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [self._prefix("passage", t) for t in texts]
        return [v.tolist() for v in self._model.embed(prefixed, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self._prefix("query", text)]))).tolist()


class FastEmbedBM25(SparseEmbeddings):
    """BM25 com stemmer e stopwords em português. O IDF é aplicado pelo Qdrant."""

    def __init__(self, model_name: str = "Qdrant/bm25", language: str = "portuguese"):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name, language=language)

    @staticmethod
    def _to_vector(embedding) -> SparseVector:
        return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._to_vector(e) for e in self._model.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return self._to_vector(next(iter(self._model.query_embed(text))))
