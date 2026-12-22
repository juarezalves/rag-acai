"""Catálogo de fontes (data/sources.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str
    titulo: str
    autores: list[str] = Field(default_factory=list)
    ano: int | None = None
    unidade: str
    tipo: str
    temas: list[str] = Field(default_factory=list)
    pagina_item: str | None = None
    pdf: str
    licenca: str
    licenca_conferida: bool = False

    @property
    def citation(self) -> str:
        """Referência curta para mostrar ao produtor, por exemplo 'Embrapa Amapá, 2012'."""
        ano = self.ano if self.ano else "s.d."
        return f"{self.unidade}, {ano}"

    @property
    def link(self) -> str:
        return self.pagina_item or self.pdf


def load_sources(path: Path) -> list[Source]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources = [Source(**item) for item in data["fontes"]]
    ids = [s.id for s in sources]
    duplicated = {i for i in ids if ids.count(i) > 1}
    if duplicated:
        raise ValueError(f"ids de fonte repetidos em {path}: {sorted(duplicated)}")
    return sources


def sources_by_id(path: Path) -> dict[str, Source]:
    return {s.id: s for s in load_sources(path)}
