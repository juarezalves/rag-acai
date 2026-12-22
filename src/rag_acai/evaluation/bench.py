"""Mede velocidade e qualidade da busca com reranker, sem chamar o LLM.

Para cada configuração (modelo de reranker, threads do onnxruntime, tamanho do
trecho e número de candidatos), roda as perguntas do conjunto de avaliação só
até o rerank e mede:

- tempo de busca e de rerank por pergunta (p50 e p95);
- hit@k e MRR nas perguntas dentro do escopo;
- abstenção nas perguntas fora do escopo (nenhum trecho acima do limiar).

A linha "nenhum" usa só a ordem da fusão RRF, sem reranker. Ela mostra quanto o
reranker acrescenta em qualidade, mas não tem como abster: o score do RRF não é
uma medida de relevância, então a abstenção aparece como "n/a".
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from rag_acai.evaluation.dataset import EvalItem
from rag_acai.evaluation.metrics import percentile, reciprocal_rank
from rag_acai.retrieval.query_expansion import Glossary
from rag_acai.retrieval.rerank import Reranker
from rag_acai.retrieval.store import HybridIndex

NO_RERANKER = "nenhum"


@dataclass
class BenchConfig:
    name: str
    reranker: Reranker | None  # None = sem reranker, só a ordem do RRF
    candidates: int
    max_chars: int | str = "-"
    threads: int | str = "padrão"


def bench_retrieval(
    index: HybridIndex,
    glossary: Glossary,
    config: BenchConfig,
    items: Sequence[EvalItem],
    retrieve_k: int = 30,
    top_n: int = 5,
    min_relevance: float = 0.3,
) -> dict[str, float | str | int]:
    retrieve_times, rerank_times = [], []
    hits, rr, inside = 0, 0.0, 0
    abstained, outside = 0, 0
    reranker = config.reranker

    # Uma pergunta de aquecimento: a primeira chamada carrega o modelo e não deve contar.
    if items and reranker is not None:
        warm = index.search(items[0].pergunta, k=retrieve_k)
        reranker.rerank(items[0].pergunta, warm[: config.candidates], top_n)

    for item in items:
        start = time.perf_counter()
        candidates = index.search(
            item.pergunta, sparse_query=glossary.expand(item.pergunta), k=retrieve_k
        )
        mid = time.perf_counter()
        if reranker is None:
            context = [d.document.metadata["source_id"] for d in candidates[:top_n]]
        else:
            ranked = reranker.rerank(item.pergunta, candidates[: config.candidates], top_n)
            context = [d.document.metadata["source_id"] for d in ranked if d.score >= min_relevance]
        end = time.perf_counter()
        retrieve_times.append(mid - start)
        rerank_times.append(end - mid)

        if item.escopo == "dentro":
            inside += 1
            hits += any(s in item.fontes_esperadas for s in context)
            rr += reciprocal_rank(item.fontes_esperadas, context)
        else:
            outside += 1
            abstained += not context

    return {
        "configuracao": config.name,
        "threads": config.threads,
        "max_chars": config.max_chars,
        "candidatos": config.candidates if reranker is not None else "-",
        "busca_p50_s": percentile(retrieve_times, 0.5),
        "rerank_p50_s": percentile(rerank_times, 0.5),
        "rerank_p95_s": percentile(rerank_times, 0.95),
        "hit_at_k": round(hits / inside, 3) if inside else 0.0,
        "mrr": round(rr / inside, 3) if inside else 0.0,
        "abstencao_fora": (
            "n/a" if reranker is None else round(abstained / outside, 3) if outside else 0.0
        ),
    }


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return ""
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(lines)
