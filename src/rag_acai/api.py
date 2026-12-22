"""API HTTP. É a porta de entrada que o canal de WhatsApp vai chamar na próxima fase."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from rag_acai import __version__
from rag_acai.graph.citations import Citation

app = FastAPI(
    title="RAG Açaí",
    version=__version__,
    description="Responde dúvidas de manejo de açaí citando os manuais públicos da Embrapa.",
)


class Pergunta(BaseModel):
    pergunta: str = Field(
        min_length=3, max_length=1000, examples=["Quantos pés deixo em cada touceira?"]
    )
    sessao: str | None = None


class Resposta(BaseModel):
    pergunta: str
    resposta: str
    status: str
    fontes: list[Citation]
    consulta_usada: str | None = None
    score_maximo: float
    tentativas: int


def get_graph_dep():
    from rag_acai.service import get_graph

    return get_graph()


@app.get("/saude")
def saude() -> dict[str, str]:
    return {"status": "ok", "versao": __version__}


@app.post("/perguntar", response_model=Resposta)
def perguntar(body: Pergunta, graph: Annotated[Any, Depends(get_graph_dep)]) -> Resposta:
    from rag_acai.service import ask

    return Resposta(**ask(body.pergunta, graph=graph, session_id=body.sessao))
