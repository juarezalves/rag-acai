from rag_acai.config import PROJECT_ROOT
from rag_acai.retrieval.query_expansion import Glossary
from rag_acai.retrieval.rerank import sigmoid


def test_glossary_adds_synonyms_ignoring_accents(glossary):
    extra = glossary.synonyms_for("Quantos PÉS deixo na Moita?")
    assert extra == ["touceira", "perfilhos"]  # não repete "moita", que já está na pergunta


def test_glossary_leaves_unrelated_question_alone(glossary):
    assert glossary.expand("Quando colher o cacho?") == "Quando colher o cacho?"


def test_project_glossary_loads():
    g = Glossary.from_yaml(PROJECT_ROOT / "data" / "glossario.yaml")
    assert "perfilhos" in g.synonyms_for("quantos pés deixo na touceira")


def test_project_glossary_covers_questions_the_gate_refused():
    """q05 e q27 do conjunto de avaliação foram recusadas pelo porteiro na medição."""
    g = Glossary.from_yaml(PROJECT_ROOT / "data" / "glossario.yaml")
    q05 = g.synonyms_for("Qual pé eu corto primeiro quando vou fazer o desbaste da moita?")
    q27 = g.synonyms_for("Apareceram manchas nas folhas das mudas no viveiro, o que pode ser?")
    assert {"estipe", "touceira"} <= set(q05)
    assert "doença" in q27


def test_hybrid_search_ranks_relevant_chunk_first(index):
    results = index.search("como escolher sementes para mudas", k=3)
    assert results[0].document.metadata["section"] == "Escolha das sementes"


def test_sparse_expansion_finds_technical_term(index, glossary):
    question = "o que tirar da moita"

    def rank_of_desbaste(sparse_query):
        results = index.search(question, sparse_query=sparse_query, k=5)
        sections = [r.document.metadata["section"] for r in results]
        return sections.index("Desbaste da touceira")

    assert rank_of_desbaste(glossary.expand(question)) == 0
    assert rank_of_desbaste(None) > 0  # sem o glossário, "moita" não acha "touceira"


def test_filter_by_source(index):
    results = index.search("manejo", k=10, source_ids=["manual-mudas"])
    assert results
    assert {r.document.metadata["source_id"] for r in results} == {"manual-mudas"}


def test_reindex_is_idempotent(index):
    before = index.count()
    from tests.conftest import SYNTHETIC_CORPUS

    index.add(SYNTHETIC_CORPUS)
    assert index.count() == before


def test_sigmoid_normalizes_logits():
    assert sigmoid(0) == 0.5
    assert 0 < sigmoid(-5) < 0.01 < 0.99 < sigmoid(5) < 1
