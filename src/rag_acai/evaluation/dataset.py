"""Leitura e validação do conjunto de avaliação (eval/perguntas.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class EvalItem(BaseModel):
    id: str
    pergunta: str
    escopo: Literal["dentro", "fora"]
    topico: str
    fontes_esperadas: list[str] = Field(default_factory=list)
    resposta_referencia: str | None = None

    @model_validator(mode="after")
    def _check_sources(self) -> EvalItem:
        if self.escopo == "dentro" and not self.fontes_esperadas:
            raise ValueError(f"{self.id}: pergunta dentro do escopo precisa de fontes_esperadas")
        if self.escopo == "fora" and self.fontes_esperadas:
            raise ValueError(f"{self.id}: pergunta fora do escopo não tem fonte esperada")
        return self


def load_dataset(path: Path) -> list[EvalItem]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = [EvalItem(**q) for q in data["perguntas"]]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("ids repetidos no conjunto de avaliação")
    return items
