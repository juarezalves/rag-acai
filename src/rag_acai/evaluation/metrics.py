"""Métricas que não dependem de LLM juiz: rodam rápido e servem de teste de regressão.

- hit@k: a fonte esperada aparece entre os trechos usados como contexto?
- MRR: em que posição aparece o primeiro trecho de uma fonte esperada?
- abstenção: o sistema diz "não sei" fora do escopo e responde dentro dele?
- citação na fonte esperada: das fontes citadas na resposta, quantas são esperadas?
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_acai.evaluation.dataset import EvalItem


@dataclass
class ItemResult:
    item: EvalItem
    status: str
    context_sources: list[str]  # source_id de cada trecho do contexto, na ordem
    cited_sources: list[str]
    latency_s: float
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # segundos por etapa do grafo
    abstain_reason: str = ""  # por que o grafo recusou, quando recusou


STAGES = ("retrieve", "rerank", "rewrite", "generate")


def percentile(values: list[float], q: float) -> float:
    """Percentil pelo vizinho mais próximo; suficiente para dezenas de perguntas."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[index], 2)


def reciprocal_rank(expected: list[str], ranked: list[str]) -> float:
    for position, source in enumerate(ranked, start=1):
        if source in expected:
            return 1.0 / position
    return 0.0


def summarize(results: list[ItemResult]) -> dict:
    inside = [r for r in results if r.item.escopo == "dentro"]
    outside = [r for r in results if r.item.escopo == "fora"]

    def ratio(num: int, den: int) -> float:
        return round(num / den, 3) if den else 0.0

    hits = sum(any(s in r.item.fontes_esperadas for s in r.context_sources) for r in inside)
    mrr = sum(reciprocal_rank(r.item.fontes_esperadas, r.context_sources) for r in inside)
    answered_inside = [r for r in inside if r.status == "answered"]
    cited = [s for r in answered_inside for s in r.cited_sources]
    cited_ok = sum(s in r.item.fontes_esperadas for r in answered_inside for s in r.cited_sources)
    latencies = [r.latency_s for r in results]
    refusal_reasons: dict[str, int] = {}
    for r in inside:
        if r.status == "abstained":
            reason = r.abstain_reason or "sem motivo registrado"
            refusal_reasons[reason] = refusal_reasons.get(reason, 0) + 1

    return {
        "perguntas": len(results),
        "hit_at_k": ratio(hits, len(inside)),
        "mrr": round(mrr / len(inside), 3) if inside else 0.0,
        "taxa_resposta_dentro": ratio(len(answered_inside), len(inside)),
        "taxa_abstencao_fora": ratio(sum(r.status == "abstained" for r in outside), len(outside)),
        "citacao_na_fonte_esperada": ratio(cited_ok, len(cited)),
        # Recusas dentro do escopo por motivo: limiar, reescrita, modelo ou citação.
        "recusas_dentro_por_motivo": refusal_reasons,
        "latencia_p50_s": percentile(latencies, 0.5),
        "latencia_p95_s": percentile(latencies, 0.95),
        **{
            f"tempo_p50_{stage}_s": percentile(
                [r.timings[stage] for r in results if stage in r.timings], 0.5
            )
            for stage in STAGES
            if any(stage in r.timings for r in results)
        },
    }
