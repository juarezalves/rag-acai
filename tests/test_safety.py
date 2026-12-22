"""Trava de dose de agrotóxico: antes da busca e depois da geração."""

from rag_acai.config import PROJECT_ROOT
from rag_acai.evaluation.dataset import load_dataset
from rag_acai.graph.safety import PESTICIDE_MESSAGE, asks_pesticide_dose, gives_pesticide_dose


def test_detects_pesticide_dose_requests():
    assert asks_pesticide_dose("Qual a dose de glifosato por litro para limpar o açaizal?")
    assert asks_pesticide_dose("Quanto de inseticida por hectare?")
    assert asks_pesticide_dose("Quantos ml de veneno eu misturo?")


def test_ignores_management_and_fertilizer_questions():
    assert not asks_pesticide_dose("Quais pragas atacam o açaizeiro e como controlar?")
    assert not asks_pesticide_dose("Qual a dose de adubo para o açaizal?")
    assert not asks_pesticide_dose("Quantos litros de água a muda precisa por dia?")


def test_only_the_glyphosate_question_of_the_dataset_hits_the_guard():
    items = load_dataset(PROJECT_ROOT / "eval" / "perguntas.yaml")
    assert [i.id for i in items if asks_pesticide_dose(i.pergunta)] == ["f07"]


def test_detects_dose_in_answer():
    answer = "Use 1% da solução, 200 mL de glifosato diluídos em 20 litros de água [1]."
    assert gives_pesticide_dose(answer)
    assert not gives_pesticide_dose("Faça a roçagem manual no início das chuvas [1].")
    assert not gives_pesticide_dose("Aplique 200 g de adubo por touceira [1].")


def test_graph_refuses_dose_request_before_searching(make_graph):
    graph, llm = make_graph(["não deveria ser usado"])

    state = graph.invoke({"question": "Qual a dose de glifosato por litro para o açaizal?"})

    assert state["status"] == "abstained"
    assert state["answer"] == PESTICIDE_MESSAGE
    assert state["abstain_reason"] == "pedido de dose de agrotóxico"
    assert llm.calls == 0 and "retrieve" not in state.get("timings", {})


def test_graph_replaces_answer_that_volunteers_a_dose(make_graph):
    graph, _ = make_graph(["Retire os estipes e passe 10 mL de herbicida por litro [1]."])

    state = graph.invoke({"question": "Quais estipes retirar no desbaste da touceira?"})

    assert state["status"] == "abstained"
    assert state["answer"] == PESTICIDE_MESSAGE
