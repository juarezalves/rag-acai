"""Baixa os PDFs listados em data/sources.yaml dos repositórios oficiais da Embrapa."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import httpx

from rag_acai.sources import Source, load_sources

log = logging.getLogger(__name__)

USER_AGENT = "rag-acai/0.1 (projeto educacional; download de manuais publicos)"


def pdf_path(raw_dir: Path, source: Source) -> Path:
    return raw_dir / f"{source.id}.pdf"


def download_all(sources_file: Path, raw_dir: Path, force: bool = False) -> dict[str, str]:
    """Baixa cada PDF que ainda não existe. Devolve {id: status}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = raw_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    status: dict[str, str] = {}

    with httpx.Client(
        follow_redirects=True, timeout=120, headers={"User-Agent": USER_AGENT}
    ) as client:
        for source in load_sources(sources_file):
            target = pdf_path(raw_dir, source)
            if target.exists() and not force:
                status[source.id] = "já existia"
                continue
            try:
                response = client.get(source.pdf)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                log.warning("falha ao baixar %s: %s", source.id, exc)
                status[source.id] = f"erro: {exc}"
                continue
            if not response.content.startswith(b"%PDF"):
                status[source.id] = "erro: resposta não é um PDF"
                continue
            target.write_bytes(response.content)
            manifest[source.id] = {
                "url": source.pdf,
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "bytes": len(response.content),
            }
            status[source.id] = "baixado"

    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return status
