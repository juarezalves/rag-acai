"""Roda o conjunto de avaliação no grafo e grava um relatório em eval/resultados/."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

from rag_acai.evaluation.dataset import EvalItem, load_dataset
from rag_acai.evaluation.metrics import ItemResult, summarize

log = logging.getLogger(__name__)


def run_item(graph, item: EvalItem) -> ItemResult:
    start = time.perf_counter()
    state = graph.invoke({"question": item.pergunta})
    elapsed = time.perf_counter() - start
    context = state.get("context", [])
    return ItemResult(
        item=item,
        status=state["status"],
        context_sources=[d.document.metadata["source_id"] for d in context],
        cited_sources=[c.source_id for c in state.get("citations", [])],
        latency_s=elapsed,
        answer=state.get("answer", ""),
        contexts=[d.document.page_content for d in context],
        timings=state.get("timings", {}),
        abstain_reason=state.get("abstain_reason", "") if state["status"] == "abstained" else "",
    )


def run_eval(graph, dataset_file: Path, out_dir: Path | None = None) -> dict:
    items = load_dataset(dataset_file)
    results = []
    for i, item in enumerate(items, start=1):
        result = run_item(graph, item)
        stages = " ".join(f"{k}={v:.1f}s" for k, v in result.timings.items())
        log.info(
            "[%d/%d] %s %s em %.1fs (%s)%s",
            i,
            len(items),
            item.id,
            result.status,
            result.latency_s,
            stages,
            f" motivo: {result.abstain_reason}" if result.abstain_reason else "",
        )
        results.append(result)
    summary = summarize(results)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        report = {
            "resumo": summary,
            "itens": [
                {
                    "id": r.item.id,
                    "pergunta": r.item.pergunta,
                    "escopo": r.item.escopo,
                    "status": r.status,
                    "motivo_da_recusa": r.abstain_reason,
                    "fontes_no_contexto": r.context_sources,
                    "fontes_citadas": r.cited_sources,
                    "resposta": r.answer,
                    "latencia_s": round(r.latency_s, 2),
                    "tempo_por_etapa_s": {k: round(v, 2) for k, v in r.timings.items()},
                }
                for r in results
            ],
        }
        (out_dir / f"avaliacao-{stamp}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )
    return {"summary": summary, "results": results}


def ragas_scores(results: list[ItemResult], llm, embeddings) -> dict:
    """Fidelidade e relevância da resposta com Ragas (precisa de `pip install 'rag-acai[eval]'`).

    Avalia só as perguntas respondidas dentro do escopo. Não precisa de resposta de
    referência; quando `resposta_referencia` estiver preenchida no YAML, dá para
    acrescentar context_recall e answer_correctness.
    """
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    rows = [
        {
            "user_input": r.item.pergunta,
            "response": r.answer,
            "retrieved_contexts": r.contexts,
        }
        for r in results
        if r.item.escopo == "dentro" and r.status == "answered"
    ]
    if not rows:
        return {}
    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )
    df = result.to_pandas()
    columns = [c for c in ("faithfulness", "answer_relevancy") if c in df.columns]
    return {c: round(float(df[c].mean()), 3) for c in columns}
