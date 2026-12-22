"""Medição de tempo por etapa, limite de candidatos e comparação de rerankers."""

from rag_acai.evaluation.bench import BenchConfig, bench_retrieval, to_markdown
from rag_acai.evaluation.dataset import EvalItem
from rag_acai.evaluation.metrics import ItemResult, percentile, summarize
from rag_acai.graph.build import add_timings
from rag_acai.retrieval.rerank import FastEmbedReranker
from rag_acai.retrieval.store import ScoredDocument
from tests.conftest import SYNTHETIC_CORPUS, OverlapReranker


class SpyReranker(OverlapReranker):
    def __init__(self):
        self.seen = []

    def rerank(self, query, docs, top_n):
        self.seen.append(len(docs))
        return super().rerank(query, docs, top_n)


def test_graph_records_time_per_stage(make_graph):
    graph, _ = make_graph(["Retire os estipes velhos [1]."])

    state = graph.invoke({"question": "Quais estipes retirar no desbaste da touceira?"})

    assert set(state["timings"]) == {"retrieve", "rerank", "generate"}
    assert all(v >= 0 for v in state["timings"].values())


def test_rewrite_loop_adds_up_stage_times():
    assert add_timings({"retrieve": 1.0}, {"retrieve": 0.5, "rewrite": 2.0}) == {
        "retrieve": 1.5,
        "rewrite": 2.0,
    }


def test_reranker_only_sees_capped_candidates(index, glossary):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rag_acai.graph.build import RagDeps, build_graph

    spy = SpyReranker()
    deps = RagDeps(
        index=index,
        reranker=spy,
        glossary=glossary,
        llm=FakeListChatModel(responses=["ok [1]."]),
        retrieve_k=5,
        rerank_candidates=2,
    )
    build_graph(deps).invoke({"question": "Quais estipes retirar no desbaste da touceira?"})

    assert spy.seen == [2]


def test_fastembed_reranker_truncates_and_batches():
    calls = {}

    class FakeCrossEncoder:
        def rerank(self, query, texts, batch_size):
            calls["texts"], calls["batch_size"] = texts, batch_size
            return [float(len(t)) for t in texts]

    reranker = FastEmbedReranker.__new__(FastEmbedReranker)
    reranker._model, reranker.max_chars, reranker._batch_size = FakeCrossEncoder(), 20, 4
    docs = [ScoredDocument(d, 0.0) for d in SYNTHETIC_CORPUS[:3]]

    ranked = reranker.rerank("pergunta", docs, top_n=2)

    assert all(len(t) <= 20 for t in calls["texts"])
    assert calls["batch_size"] == 4
    assert len(ranked) == 2 and 0.0 < ranked[0].score <= 1.0


def test_summary_reports_percentiles_per_stage():
    item = EvalItem(id="a", pergunta="x?", escopo="dentro", topico="t", fontes_esperadas=["s"])
    results = [
        ItemResult(item, "answered", ["s"], ["s"], 3.0, timings={"rerank": 2.0, "generate": 1.0}),
        ItemResult(item, "answered", ["s"], ["s"], 5.0, timings={"rerank": 4.0, "generate": 1.0}),
    ]
    summary = summarize(results)
    assert summary["latencia_p95_s"] == 5.0
    assert summary["tempo_p50_rerank_s"] in (2.0, 4.0)
    assert "tempo_p50_rewrite_s" not in summary
    assert percentile([], 0.5) == 0.0


def test_bench_measures_speed_and_quality(index, glossary):
    items = [
        EvalItem(
            id="a",
            pergunta="Quais estipes retirar no desbaste da touceira?",
            escopo="dentro",
            topico="manejo",
            fontes_esperadas=["manual-manejo"],
        ),
        EvalItem(id="b", pergunta="Qual o preço do dólar?", escopo="fora", topico="x"),
    ]

    row = bench_retrieval(index, glossary, BenchConfig("sobreposicao", OverlapReranker(), 3), items)

    assert row["hit_at_k"] == 1.0
    assert row["abstencao_fora"] == 1.0
    assert row["rerank_p50_s"] >= 0
    assert to_markdown([row]).startswith("| configuracao |")


def test_bench_without_reranker_uses_rrf_order(index, glossary):
    items = [
        EvalItem(
            id="a",
            pergunta="Quais estipes retirar no desbaste da touceira?",
            escopo="dentro",
            topico="manejo",
            fontes_esperadas=["manual-manejo"],
        ),
        EvalItem(id="b", pergunta="Qual o preço do dólar?", escopo="fora", topico="x"),
    ]

    row = bench_retrieval(index, glossary, BenchConfig("sem reranker", None, 0), items)

    assert row["hit_at_k"] == 1.0
    assert row["abstencao_fora"] == "n/a"
    assert row["candidatos"] == "-"
