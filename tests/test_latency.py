"""Medição de tempo por etapa, limite de candidatos e comparação de rerankers."""

from rag_acai.evaluation.bench import (
    DENSE_CONFIG_NAME,
    BenchConfig,
    bench_retrieval,
    suggest_dense_threshold,
    to_markdown,
)
from rag_acai.evaluation.dataset import EvalItem
from rag_acai.evaluation.metrics import ItemResult, percentile, summarize
from rag_acai.graph.build import add_timings
from rag_acai.retrieval.rerank import DenseScoreGate, FastEmbedReranker, RerankerGate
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


ITEMS = [
    EvalItem(
        id="a",
        pergunta="Quais estipes retirar no desbaste da touceira?",
        escopo="dentro",
        topico="manejo",
        fontes_esperadas=["manual-manejo"],
    ),
    EvalItem(id="b", pergunta="Qual o preço do dólar?", escopo="fora", topico="x"),
]


def test_bench_measures_speed_and_quality(index, glossary):
    config = BenchConfig("sobreposicao", OverlapReranker(), 3, threshold=0.3)

    row = bench_retrieval(index, glossary, config, ITEMS)

    assert row["hit_at_k"] == 1.0
    assert row["responde_dentro"] == 1.0
    assert row["abstencao_fora"] == 1.0
    assert row["rerank_p50_s"] >= 0
    assert to_markdown([row]).startswith("| configuracao |")


def test_search_attaches_dense_similarity(index):
    results = index.search("desbaste da touceira estipes", k=5)
    scores = [r.document.metadata["dense_score"] for r in results]
    assert all(-1.0 <= s <= 1.0 for s in scores)
    assert max(scores) == results_top_dense(results)


def results_top_dense(results):
    best = max(results, key=lambda r: r.document.metadata["dense_score"])
    assert best.document.metadata["section"] == "Desbaste da touceira"
    return best.document.metadata["dense_score"]


def test_dense_gate_keeps_rrf_order_and_abstains_off_topic(index, glossary):
    gate = DenseScoreGate()
    on_topic = index.search("desbaste da touceira estipes", k=5)
    off_topic = index.search("preço do dólar hoje", k=5)

    ranked = gate.rerank("q", on_topic, top_n=3)

    assert [r.document for r in ranked] == [r.document for r in on_topic[:3]]
    assert max(r.score for r in ranked) > max(r.score for r in gate.rerank("q", off_topic, top_n=3))


def test_bench_with_dense_gate_and_threshold_suggestion(index, glossary):
    rows = [
        bench_retrieval(
            index, glossary, BenchConfig(DENSE_CONFIG_NAME, DenseScoreGate(), 5, t), ITEMS
        )
        for t in (0.0, 0.3, 0.99)
    ]

    assert rows[0]["abstencao_fora"] == 0.0  # sem limiar, nunca recusa
    assert rows[2]["responde_dentro"] == 0.0  # limiar alto demais, recusa tudo
    best = suggest_dense_threshold(rows, DENSE_CONFIG_NAME)
    assert best["limiar"] == 0.3
    assert best["hit_at_k"] == 1.0 and best["abstencao_fora"] == 1.0


class FakeFastEmbedReranker(OverlapReranker):
    """Ocupa o lugar do FastEmbedReranker sem baixar modelo; conta os pares pontuados."""

    pairs = 0

    def __init__(self, model_name="fake", max_chars=600, batch_size=8, threads=None):
        self.max_chars = max_chars

    def rerank(self, query, docs, top_n):
        FakeFastEmbedReranker.pairs += len(docs)
        return super().rerank(query, docs, top_n)


def test_relevance_modes_from_settings(monkeypatch):
    import rag_acai.retrieval.rerank as rerank_module
    from rag_acai.config import Settings
    from rag_acai.service import make_relevance

    monkeypatch.setattr(rerank_module, "FastEmbedReranker", FakeFastEmbedReranker)
    base = Settings(_env_file=None)

    gate, threshold = make_relevance(base)
    assert isinstance(gate, RerankerGate) and gate.gate_k == base.gate_k
    assert threshold == base.gate_min_relevance

    full, full_threshold = make_relevance(Settings(_env_file=None, reranker_mode="completo"))
    assert isinstance(full, FakeFastEmbedReranker)
    assert full_threshold == base.min_relevance

    dense, dense_threshold = make_relevance(Settings(_env_file=None, reranker_model="nenhum"))
    assert isinstance(dense, DenseScoreGate)
    assert dense_threshold == base.min_dense_score


def test_gate_scores_only_first_passages_and_keeps_rrf_order(index):
    inner = SpyReranker()
    gate = RerankerGate(inner, gate_k=2)
    docs = index.search("desbaste da touceira estipes", k=5)

    ranked = gate.rerank("Quais estipes retirar no desbaste da touceira?", docs, top_n=4)

    assert inner.seen == [2]  # o cross-encoder viu só 2 pares
    assert [r.document for r in ranked] == [d.document for d in docs[:4]]
    assert len({r.score for r in ranked}) == 1  # todos com o score do porteiro


def test_gate_lets_all_or_none_through_the_graph_threshold(make_graph, index, glossary):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rag_acai.graph.build import RagDeps, build_graph

    def graph_with_gate():
        deps = RagDeps(
            index=index,
            reranker=RerankerGate(OverlapReranker(), gate_k=1),
            glossary=glossary,
            llm=FakeListChatModel(responses=["Retire os estipes velhos [1]."]),
            retrieve_k=10,
            rerank_top_n=3,
            min_relevance=0.3,
            max_rewrites=0,
        )
        return build_graph(deps)

    answered = graph_with_gate().invoke(
        {"question": "Quais estipes retirar no desbaste da touceira?"}
    )
    refused = graph_with_gate().invoke({"question": "Qual o preço do dólar hoje?"})

    assert answered["status"] == "answered" and len(answered["context"]) == 3
    assert refused["status"] == "abstained" and refused["context"] == []


def test_medir_command_runs_dense_sweep_and_suggests(index, monkeypatch, tmp_path, capsys):
    import shutil

    import rag_acai.cli as cli
    import rag_acai.service as service
    from rag_acai.config import PROJECT_ROOT

    (tmp_path / "eval").mkdir()
    shutil.copy(PROJECT_ROOT / "eval" / "perguntas.yaml", tmp_path / "eval" / "perguntas.yaml")
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(service, "make_index", lambda settings: index)

    code = cli.main(
        ["medir", "--rerankers", "nenhum", "--limiares-densos", "0,0.3", "--limite", "4"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Limiar denso sugerido: MIN_DENSE_SCORE=0.3" in out
    assert list((tmp_path / "eval" / "resultados").glob("latencia-*.md"))


def test_medir_compares_gate_with_full_rerank(index, monkeypatch, tmp_path, capsys):
    import shutil

    import rag_acai.cli as cli
    import rag_acai.retrieval.rerank as rerank_module
    import rag_acai.service as service
    from rag_acai.config import PROJECT_ROOT

    (tmp_path / "eval").mkdir()
    shutil.copy(PROJECT_ROOT / "eval" / "perguntas.yaml", tmp_path / "eval" / "perguntas.yaml")
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(service, "make_index", lambda settings: index)
    monkeypatch.setattr(rerank_module, "FastEmbedReranker", FakeFastEmbedReranker)

    code = cli.main(
        ["medir", "--rerankers", "fake", "--porteiro", "1,2", "--candidatos", "8", "--limite", "3"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "porteiro 1: fake" in out and "porteiro 2: fake" in out
    assert "| fake |" in out  # linha do rerank completo
    assert list((tmp_path / "eval" / "resultados").glob("latencia-*-erros.json"))


def test_sweep_reuses_one_pass_for_all_thresholds(index, glossary):
    from rag_acai.evaluation.bench import bench_sweep

    spy = SpyReranker()
    rows, misses = bench_sweep(
        index, glossary, BenchConfig("spy", spy, 3), ITEMS, thresholds=[0.0, 0.3, 0.99]
    )

    assert len(spy.seen) == len(ITEMS) + 1  # uma passada (mais o aquecimento)
    assert [r["limiar"] for r in rows] == [0.0, 0.3, 0.99]
    assert misses[0]["respondidas_fora"] == ["b"]  # sem limiar, responde até o dólar
    assert misses[1] == {
        "configuracao": "spy",
        "limiar": 0.3,
        "recusadas_dentro": [],
        "respondidas_fora": [],
    }
    assert misses[2]["recusadas_dentro"] == ["a"]
