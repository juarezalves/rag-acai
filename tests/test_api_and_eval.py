from fastapi.testclient import TestClient

from rag_acai.api import app, get_graph_dep
from rag_acai.config import PROJECT_ROOT
from rag_acai.evaluation.dataset import load_dataset
from rag_acai.evaluation.metrics import ItemResult, reciprocal_rank, summarize
from rag_acai.evaluation.run import run_eval
from rag_acai.sources import load_sources

DATASET = PROJECT_ROOT / "eval" / "perguntas.yaml"


def test_api_returns_answer_with_sources(make_graph):
    graph, _ = make_graph(["Deixe os estipes mais vigorosos [1]."])
    app.dependency_overrides[get_graph_dep] = lambda: graph
    try:
        client = TestClient(app)
        assert client.get("/saude").json()["status"] == "ok"
        body = client.post(
            "/perguntar", json={"pergunta": "Quais estipes deixar no desbaste da touceira?"}
        ).json()
    finally:
        app.dependency_overrides.clear()

    assert body["status"] == "answered"
    assert body["fontes"][0]["source_id"] == "manual-manejo"


def test_api_validates_input(make_graph):
    graph, _ = make_graph(["não usado"])
    app.dependency_overrides[get_graph_dep] = lambda: graph
    try:
        client = TestClient(app)
        assert client.post("/perguntar", json={"pergunta": "oi"}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_sources_catalog_is_valid():
    sources = load_sources(PROJECT_ROOT / "data" / "sources.yaml")
    assert len(sources) >= 5
    assert all(s.pdf.startswith("https://") for s in sources)


def test_eval_dataset_points_to_known_sources():
    known = {s.id for s in load_sources(PROJECT_ROOT / "data" / "sources.yaml")}
    items = load_dataset(DATASET)
    assert sum(i.escopo == "fora" for i in items) >= 5
    for item in items:
        assert set(item.fontes_esperadas) <= known, item.id


def test_reciprocal_rank():
    assert reciprocal_rank(["b"], ["a", "b", "c"]) == 0.5
    assert reciprocal_rank(["z"], ["a"]) == 0.0


def test_summarize_metrics():
    from rag_acai.evaluation.dataset import EvalItem

    inside = EvalItem(id="a", pergunta="x?", escopo="dentro", topico="t", fontes_esperadas=["s1"])
    outside = EvalItem(id="b", pergunta="y?", escopo="fora", topico="t")
    results = [
        ItemResult(inside, "answered", ["s2", "s1"], ["s1"], 1.0),
        ItemResult(outside, "abstained", [], [], 0.5),
    ]
    summary = summarize(results)
    assert summary["hit_at_k"] == 1.0
    assert summary["mrr"] == 0.5
    assert summary["taxa_abstencao_fora"] == 1.0
    assert summary["citacao_na_fonte_esperada"] == 1.0


def test_run_eval_end_to_end_with_fakes(make_graph, tmp_path):
    dataset = tmp_path / "perguntas.yaml"
    dataset.write_text(
        "perguntas:\n"
        "  - {id: a, pergunta: 'Quais estipes retirar no desbaste da touceira?', escopo: dentro,"
        " topico: manejo, fontes_esperadas: [manual-manejo]}\n"
        "  - {id: b, pergunta: 'Qual o preço do dólar?', escopo: fora, topico: x}\n",
        encoding="utf-8",
    )
    graph, _ = make_graph(["Retire os estipes velhos [1]."], max_rewrites=0)

    out = run_eval(graph, dataset, tmp_path / "resultados")

    assert out["summary"]["hit_at_k"] == 1.0
    assert out["summary"]["taxa_abstencao_fora"] == 1.0
    assert out["summary"]["recusas_dentro_por_motivo"] == {}
    reasons = [r.abstain_reason for r in out["results"]]
    assert reasons == ["", "nenhum trecho passou do limiar de relevância"]
    assert list((tmp_path / "resultados").glob("avaliacao-*.json"))


def test_summary_counts_in_scope_refusals_by_reason():
    from rag_acai.evaluation.dataset import EvalItem

    item = EvalItem(id="a", pergunta="x?", escopo="dentro", topico="t", fontes_esperadas=["s1"])
    results = [
        ItemResult(
            item, "abstained", ["s1"], [], 1.0, abstain_reason="resposta sem citação válida"
        ),
        ItemResult(item, "abstained", [], [], 1.0, abstain_reason="resposta sem citação válida"),
        ItemResult(item, "answered", ["s1"], ["s1"], 1.0),
    ]
    assert summarize(results)["recusas_dentro_por_motivo"] == {"resposta sem citação válida": 2}
