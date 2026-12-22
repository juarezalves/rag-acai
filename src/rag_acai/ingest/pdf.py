"""Extração de texto dos PDFs, mantendo página e seção de cada trecho.

Manuais da Embrapa têm títulos de seção em fonte maior ou em negrito. Detectamos
esses títulos pelo tamanho da fonte em relação ao corpo do texto, para que cada
trecho carregue a seção de onde veio ("Colheita e pós-colheita", por exemplo).
Isso melhora a citação e permite filtrar por tema.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pymupdf

HEADING_RATIO = 1.15  # fonte pelo menos 15% maior que o corpo
MAX_HEADING_CHARS = 90


@dataclass(frozen=True)
class PageBlock:
    """Texto de uma página que pertence a uma única seção."""

    page: int  # 1-based, como o produtor veria no PDF
    section: str
    text: str


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")  # hífen condicional
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # palavra quebrada no fim da linha
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _lines(page: pymupdf.Page) -> list[tuple[str, float, bool]]:
    """Linhas da página como (texto, maior tamanho de fonte, negrito)."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in spans).strip()
            size = max(s["size"] for s in spans)
            bold = all(s["flags"] & 16 for s in spans)  # bit 4 = negrito
            lines.append((text, size, bold))
    return lines


def _is_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    if len(text) > MAX_HEADING_CHARS or len(text) < 3:
        return False
    if text.endswith((".", ",", ";")) or text[0].islower():
        return False
    if re.fullmatch(r"[\d\s.,/-]+", text):  # número de página, datas
        return False
    return size >= body_size * HEADING_RATIO or (bold and size >= body_size)


def extract_blocks(pdf_file: Path) -> list[PageBlock]:
    """Lê o PDF e devolve blocos (página, seção, texto) na ordem de leitura."""
    doc = pymupdf.open(pdf_file)
    try:
        all_lines = [_lines(page) for page in doc]
        sizes = [size for page in all_lines for _, size, _ in page]
        if not sizes:
            return []
        body_size = statistics.median(sizes)

        blocks: list[PageBlock] = []
        section = "Introdução"
        for page_number, lines in enumerate(all_lines, start=1):
            buffer: list[str] = []
            for text, size, bold in lines:
                if _is_heading(text, size, bold, body_size):
                    if buffer:
                        blocks.append(PageBlock(page_number, section, _clean("\n".join(buffer))))
                        buffer = []
                    section = text
                else:
                    buffer.append(text)
            if buffer:
                blocks.append(PageBlock(page_number, section, _clean("\n".join(buffer))))
        return [b for b in blocks if b.text]
    finally:
        doc.close()
