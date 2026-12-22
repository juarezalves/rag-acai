"""Mede velocidade e qualidade da busca com reranker, sem chamar o LLM.

Para cada configuração (modelo de reranker, threads do onnxruntime, tamanho do
trecho e número de candidatos), roda as perguntas do conjunto de avaliação só
até o rerank e mede:

- tempo de busca e de rerank por pergunta (p50 e p95);
- hit@k e MRR nas perguntas dentro do escopo;
- abstenção nas perguntas fora do escopo (nenhum trecho acima do limiar).

A configuração "nenhum" usa a ordem da fusão RRF, sem reranker, e a similaridade
densa (cosseno) como limiar de relevância. Ela roda uma vez para cada limiar, e
`suggest_dense_threshold` escolhe o que melhor equilibra hit@k e abstenção.

Para a comparação ser justa, hit@k conta só as perguntas em que algum trecho passou
do limiar: uma pergunta dentro do escopo que o sistema recusou conta como erro.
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
DENSE_CONFIG_NAME = "sem reranker (RRF + limiar denso)"


@dataclass
class BenchConfig:
    name: str
    reranker: Reranker
    candidates: int
    threshold: float = 0.0
    max_chars: int | str = "-"
    threads: int | str = "-"


def bench_retrieval(
    index: HybridIndex,
    glossary: Glossary,
    config: BenchConfig,
    items: Sequence[EvalItem],
    retrieve_k: int = 30,
    top_n: int = 5,
) -> dict[str, float | str | int]:
    retrieve_times, rerank_times = [], []
    hits, rr, inside, answered = 0, 0.0, 0, 0
    abstained, outside = 0, 0
    reranker = config.reranker

    # Uma pergunta de aquecimento: a primeira chamada carrega o modelo e não deve contar.
    if items:
        warm = index.search(items[0].pergunta, k=retrieve_k)
        reranker.rerank(items[0].pergunta, warm[: config.candidates], top_n)

    for item in items:
        start = time.perf_counter()
        candidates = index.search(
            item.pergunta, sparse_query=glossary.expand(item.pergunta), k=retrieve_k
        )
        mid = time.perf_counter()
        ranked = reranker.rerank(item.pergunta, candidates[: config.candidates], top_n)
        context = [d.document.metadata["source_id"] for d in ranked if d.score >= config.threshold]
        end = time.perf_counter()
        retrieve_times.append(mid - start)
        rerank_times.append(end - mid)

        if item.escopo == "dentro":
            inside += 1
            answered += bool(context)
            hits += any(s in item.fontes_esperadas for s in context)
            rr += reciprocal_rank(item.fontes_esperadas, context)
        else:
            outside += 1
            abstained += not context

    return {
        "configuracao": config.name,
        "threads": config.threads,
        "max_chars": config.max_chars,
        "candidatos": config.candidates,
        "limiar": config.threshold,
        "busca_p50_s": percentile(retrieve_times, 0.5),
        "rerank_p50_s": percentile(rerank_times, 0.5),
        "rerank_p95_s": percentile(rerank_times, 0.95),
        "hit_at_k": round(hits / inside, 3) if inside else 0.0,
        "mrr": round(rr / inside, 3) if inside else 0.0,
        "responde_dentro": round(answered / inside, 3) if inside else 0.0,
        "abstencao_fora": round(abstained / outside, 3) if outside else 0.0,
    }


def suggest_dense_threshold(rows: list[dict], dense_name: str) -> dict | None:
    """Entre as linhas sem reranker com limiar, a que maximiza hit@k + abstenção fora.

    Empate: fica o limiar menor, que recusa menos perguntas legítimas.
    """
    candidates = [r for r in rows if r["configuracao"] == dense_name and r["limiar"] > 0]
    if not candidates:
        return None
    return max(candidates, key=lambda r: (r["hit_at_k"] + r["abstencao_fora"], -r["limiar"]))


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return ""
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(lines)
