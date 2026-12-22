"""Monta as dependências reais a partir da configuração e expõe `ask` e `ingest`."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from rag_acai.config import Settings, get_settings
from rag_acai.graph.build import RagDeps, build_graph
from rag_acai.ingest.chunking import chunk_blocks
from rag_acai.ingest.download import pdf_path
from rag_acai.ingest.pdf import extract_blocks
from rag_acai.observability import langfuse_callbacks
from rag_acai.retrieval.query_expansion import Glossary
from rag_acai.retrieval.store import HybridIndex, make_client
from rag_acai.sources import load_sources

log = logging.getLogger(__name__)


def make_index(settings: Settings) -> HybridIndex:
    from rag_acai.retrieval.encoders import FastEmbedBM25, FastEmbedDense

    client = make_client(settings.qdrant_url, settings.qdrant_api_key, str(settings.qdrant_path))
    return HybridIndex(
        client,
        settings.collection,
        dense=FastEmbedDense(settings.dense_model, threads=settings.onnx_threads),
        sparse=FastEmbedBM25(settings.sparse_model, settings.sparse_language),
    )


def make_llm(settings: Settings):
    if not settings.llm_model:
        raise RuntimeError(
            "Defina LLM_MODEL no .env, no formato provedor:modelo "
            "(ex.: openai:gpt-4.1-mini ou ollama:qwen2.5:7b)."
        )
    from langchain.chat_models import init_chat_model

    return init_chat_model(settings.llm_model, temperature=settings.llm_temperature)


def ingest(settings: Settings | None = None) -> dict[str, int]:
    """Lê os PDFs baixados, gera trechos e recria a coleção. Devolve trechos por fonte."""
    settings = settings or get_settings()
    docs, per_source = [], {}
    for source in load_sources(settings.sources_file):
        pdf = pdf_path(settings.raw_dir, source)
        if not pdf.exists():
            log.warning("PDF ausente para %s; rode `rag-acai baixar`", source.id)
            continue
        chunks = chunk_blocks(
            extract_blocks(pdf), source, settings.chunk_size, settings.chunk_overlap
        )
        per_source[source.id] = len(chunks)
        docs.extend(chunks)
    if not docs:
        raise RuntimeError(f"Nenhum PDF encontrado em {settings.raw_dir}.")

    index = make_index(settings)
    index.recreate(dense_dim=len(index.dense.embed_query("dimensão")))
    index.add(docs)
    return per_source


def make_relevance(settings: Settings):
    """Devolve (reranker, limiar) conforme RERANKER_MODEL e RERANKER_MODE.

    - nenhum: ordem do RRF e limiar no cosseno denso;
    - porteiro (padrão): ordem do RRF, e o reranker pontua só os GATE_K primeiros trechos;
    - completo: o reranker reordena os RERANK_CANDIDATES primeiros trechos.
    """
    from rag_acai.retrieval.rerank import DenseScoreGate, FastEmbedReranker, RerankerGate

    if not settings.uses_reranker:
        return DenseScoreGate(), settings.min_dense_score
    reranker = FastEmbedReranker(
        settings.reranker_model,
        max_chars=settings.rerank_max_chars,
        batch_size=settings.rerank_batch_size,
        threads=settings.reranker_threads,
    )
    if settings.reranker_mode == "porteiro":
        return RerankerGate(reranker, settings.gate_k), settings.gate_min_relevance
    return reranker, settings.min_relevance


@lru_cache
def get_index() -> HybridIndex:
    """Um índice por processo. O Qdrant local trava a pasta: um segundo cliente no mesmo
    caminho falha, então o grafo e o Ragas usam este mesmo objeto."""
    return make_index(get_settings())


@lru_cache
def get_graph():
    settings = get_settings()
    reranker, threshold = make_relevance(settings)
    deps = RagDeps(
        index=get_index(),
        reranker=reranker,
        glossary=Glossary.from_yaml(settings.glossary_file),
        llm=make_llm(settings),
        retrieve_k=settings.retrieve_k,
        rerank_candidates=settings.rerank_candidates,
        rerank_top_n=settings.rerank_top_n,
        min_relevance=threshold,
        max_rewrites=settings.max_rewrites,
    )
    return build_graph(deps)


def ask(question: str, graph=None, session_id: str | None = None) -> dict[str, Any]:
    graph = graph or get_graph()
    config = {"callbacks": langfuse_callbacks(), "metadata": {"langfuse_session_id": session_id}}
    state = graph.invoke({"question": question}, config=config)
    return {
        "pergunta": question,
        "resposta": state["answer"],
        "status": state["status"],
        "fontes": [c.model_dump() for c in state.get("citations", [])],
        "consulta_usada": state.get("query"),
        "score_maximo": round(state.get("top_score", 0.0), 3),
        "tentativas": state.get("attempts", 0),
    }
