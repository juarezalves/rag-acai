"""O grafo e o Ragas usam o mesmo índice: o Qdrant local não aceita dois clientes na pasta."""

import argparse

import pytest

from rag_acai import cli, service


@pytest.fixture
def fresh_caches():
    cached = (service.get_index, service.get_graph)  # guardados antes de algum monkeypatch
    for f in cached:
        f.cache_clear()
    yield
    for f in cached:
        f.cache_clear()


def test_graph_and_ragas_share_one_index(monkeypatch, fresh_caches, index):
    opened = []

    def fake_make_index(_settings):
        opened.append(1)
        if len(opened) > 1:
            raise RuntimeError("Storage folder is already accessed by another instance")
        return index

    monkeypatch.setattr(service, "make_index", fake_make_index)
    monkeypatch.setattr(service, "make_llm", lambda _s: object())
    monkeypatch.setattr(service, "make_relevance", lambda _s: (object(), 0.3))
    monkeypatch.setattr(service, "build_graph", lambda deps: deps)

    deps = service.get_graph()

    assert deps.index is index
    assert service.get_index() is index
    assert len(opened) == 1


def test_avaliar_with_ragas_reuses_the_graph_index(monkeypatch, fresh_caches, index):
    import rag_acai.evaluation.run as run_mod

    seen = {}
    monkeypatch.setattr(service, "get_graph", lambda: "grafo")
    monkeypatch.setattr(service, "get_index", lambda: index)
    monkeypatch.setattr(service, "make_llm", lambda _s: "llm")

    def boom(_settings):  # antes o avaliar --ragas chamava isto e abria um 2º cliente
        raise AssertionError("abriu outro índice")

    monkeypatch.setattr(service, "make_index", boom)
    monkeypatch.setattr(
        run_mod, "run_eval", lambda graph, *_a: {"summary": {"n": 1}, "results": [graph]}
    )

    def fake_ragas(results, llm, embeddings):
        seen["embeddings"] = embeddings
        return {"fidelidade": 1.0}

    monkeypatch.setattr(run_mod, "ragas_scores", fake_ragas)

    assert cli._avaliar(argparse.Namespace(ragas=True)) == 0
    assert seen["embeddings"] is index.dense
