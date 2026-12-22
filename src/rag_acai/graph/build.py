"""Grafo LangGraph: buscar, reordenar, checar se achou fonte, responder ou dizer que não sabe.

    START -> retrieve -> rerank -> grade --(relevante)--> generate --(citou fonte)--> END
                ^                    |                        |
                |               (fraco, ainda                 +--(sem fonte válida)--+
                |                pode tentar)                                        |
                +------ rewrite <----+                                               v
                                     +--(fraco, sem tentativas)------------------> abstain -> END

O fluxo é fixo de propósito: num RAG para quem toma decisão no campo, é melhor
um caminho previsível e auditável do que um agente escolhendo ferramentas.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag_acai.graph.citations import (
    Citation,
    format_context,
    is_abstention,
    validate_citations,
)
from rag_acai.graph.prompts import (
    ABSTAIN_MESSAGE,
    ANSWER_SYSTEM,
    ANSWER_USER,
    OFF_TOPIC_TOKEN,
    REWRITE_SYSTEM,
)
from rag_acai.graph.safety import (
    PESTICIDE_MESSAGE,
    PESTICIDE_REASON,
    asks_pesticide_dose,
    gives_pesticide_dose,
)
from rag_acai.retrieval.query_expansion import Glossary
from rag_acai.retrieval.rerank import Reranker
from rag_acai.retrieval.store import HybridIndex, ScoredDocument

Status = Literal["answered", "abstained"]


def add_timings(left: dict[str, float] | None, right: dict[str, float] | None) -> dict[str, float]:
    """Soma o tempo de cada etapa; com reescrita, retrieve e rerank rodam duas vezes."""
    merged = dict(left or {})
    for stage, seconds in (right or {}).items():
        merged[stage] = merged.get(stage, 0.0) + seconds
    return merged


def timed(stage: str, node: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """Mede quanto o nó levou e grava em state["timings"][stage]."""

    @wraps(node)
    def wrapper(state):
        start = time.perf_counter()
        update = node(state)
        return {**update, "timings": {stage: time.perf_counter() - start}}

    return wrapper


class RagState(TypedDict, total=False):
    question: str
    query: str
    sparse_query: str
    candidates: list[ScoredDocument]
    context: list[ScoredDocument]
    top_score: float
    attempts: int
    answer: str
    citations: list[Citation]
    status: Status
    abstain_reason: str
    abstain_message: str
    timings: Annotated[dict[str, float], add_timings]


@dataclass
class RagDeps:
    index: HybridIndex
    reranker: Reranker
    glossary: Glossary
    llm: BaseChatModel
    retrieve_k: int = 30
    rerank_candidates: int = 12
    rerank_top_n: int = 5
    min_relevance: float = 0.3
    max_rewrites: int = 1


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def _is_off_topic(line: str) -> bool:
    """A reescrita respondeu FORA, mesmo com pontuação ou markdown em volta.

    Aceita "FORA", "FORA.", "**FORA**" e "FORA - não é sobre açaí". Só a palavra em
    maiúsculas abre a frase, para "Fora da safra, como manejar?" seguir como consulta;
    a linha que é só a palavra conta em qualquer caixa.
    """
    words = re.sub(r"[^\w\s]", " ", line).split()
    if not words:
        return False
    return words[0] == OFF_TOPIC_TOKEN or (len(words) == 1 and words[0].upper() == OFF_TOPIC_TOKEN)


def build_graph(deps: RagDeps):
    def guard(state: RagState) -> RagState:
        if asks_pesticide_dose(state["question"]):
            return {"abstain_reason": PESTICIDE_REASON, "abstain_message": PESTICIDE_MESSAGE}
        return {}

    def after_guard(state: RagState) -> Literal["retrieve", "abstain"]:
        return "abstain" if state.get("abstain_reason") else "retrieve"

    def retrieve(state: RagState) -> RagState:
        query = state.get("query") or state["question"]
        sparse_query = deps.glossary.expand(query)
        candidates = deps.index.search(query, sparse_query=sparse_query, k=deps.retrieve_k)
        return {"query": query, "sparse_query": sparse_query, "candidates": candidates}

    def rerank(state: RagState) -> RagState:
        candidates = state["candidates"][: deps.rerank_candidates]
        ranked = deps.reranker.rerank(state["query"], candidates, deps.rerank_top_n)
        context = [d for d in ranked if d.score >= deps.min_relevance]
        top = ranked[0].score if ranked else 0.0
        return {"context": context, "top_score": top}

    def grade(state: RagState) -> Literal["generate", "rewrite", "abstain"]:
        if state["context"]:
            return "generate"
        if state.get("attempts", 0) < deps.max_rewrites:
            return "rewrite"
        return "abstain"

    def rewrite(state: RagState) -> RagState:
        msg = deps.llm.invoke([SystemMessage(REWRITE_SYSTEM), HumanMessage(state["question"])])
        text = _text(msg).strip()
        new_query = text.splitlines()[0].strip() if text else state["question"]
        update: RagState = {"query": new_query, "attempts": state.get("attempts", 0) + 1}
        if _is_off_topic(new_query):
            # O LLM julgou a pergunta fora do tema (ou uma tentativa de mudar as regras):
            # recusa direto, sem buscar de novo com uma consulta inventada.
            update["abstain_reason"] = "reescrita julgou a pergunta fora do tema"
        return update

    def after_rewrite(state: RagState) -> Literal["retrieve", "abstain"]:
        return "abstain" if state.get("abstain_reason") else "retrieve"

    def generate(state: RagState) -> RagState:
        context = state["context"]
        msg = deps.llm.invoke(
            [
                SystemMessage(ANSWER_SYSTEM),
                HumanMessage(
                    ANSWER_USER.format(context=format_context(context), question=state["question"])
                ),
            ]
        )
        raw = _text(msg).strip()
        if is_abstention(raw):
            return {
                "status": "abstained",
                "abstain_reason": "modelo não achou resposta nos trechos",
            }
        if gives_pesticide_dose(raw):
            # A pergunta não pediu dose, mas a resposta trouxe: troca pela mesma mensagem.
            return {
                "status": "abstained",
                "abstain_reason": PESTICIDE_REASON,
                "abstain_message": PESTICIDE_MESSAGE,
            }
        answer, citations = validate_citations(raw, context)
        if not citations:
            # Resposta sem nenhuma fonte válida não chega ao produtor.
            return {"status": "abstained", "abstain_reason": "resposta sem citação válida"}
        return {"answer": answer, "citations": citations, "status": "answered"}

    def after_generate(state: RagState) -> Literal["abstain", "__end__"]:
        return "abstain" if state.get("status") == "abstained" else END

    def abstain(state: RagState) -> RagState:
        reason = state.get("abstain_reason") or "nenhum trecho passou do limiar de relevância"
        return {
            "answer": state.get("abstain_message") or ABSTAIN_MESSAGE,
            "citations": [],
            "status": "abstained",
            "abstain_reason": reason,
        }

    graph = StateGraph(RagState)
    graph.add_node("guard", guard)
    graph.add_node("retrieve", timed("retrieve", retrieve))
    graph.add_node("rerank", timed("rerank", rerank))
    graph.add_node("rewrite", timed("rewrite", rewrite))
    graph.add_node("generate", timed("generate", generate))
    graph.add_node("abstain", abstain)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after_guard, ["retrieve", "abstain"])
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges("rerank", grade, ["generate", "rewrite", "abstain"])
    graph.add_conditional_edges("rewrite", after_rewrite, ["retrieve", "abstain"])
    graph.add_conditional_edges("generate", after_generate, ["abstain", END])
    graph.add_edge("abstain", END)
    return graph.compile()
