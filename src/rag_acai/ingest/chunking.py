"""Divide os blocos em trechos com metadados de fonte, página e seção."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_acai.ingest.pdf import PageBlock
from rag_acai.sources import Source


def chunk_id(source_id: str, page: int, text: str) -> str:
    """Id estável: reindexar o mesmo PDF não duplica trechos."""
    digest = hashlib.sha1(f"{source_id}|{page}|{text}".encode()).hexdigest()[:16]
    return f"{source_id}:{page}:{digest}"


def chunk_blocks(
    blocks: Iterable[PageBlock],
    source: Source,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    for block in blocks:
        for piece in splitter.split_text(block.text):
            if len(piece.strip()) < 40:  # rodapés e restos de tabela
                continue
            docs.append(
                Document(
                    # A seção entra no texto indexado: ajuda a busca por palavra-chave
                    # ("colheita") e dá contexto ao reranker.
                    page_content=f"{block.section}\n{piece}",
                    metadata={
                        "chunk_id": chunk_id(source.id, block.page, piece),
                        "source_id": source.id,
                        "title": source.titulo,
                        "unit": source.unidade,
                        "year": source.ano,
                        "url": source.link,
                        "page": block.page,
                        "section": block.section,
                        "topics": source.temas,
                    },
                )
            )
    return docs
