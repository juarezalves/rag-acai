from pathlib import Path

import pymupdf

from rag_acai.ingest.chunking import chunk_blocks, chunk_id
from rag_acai.ingest.pdf import PageBlock, extract_blocks
from rag_acai.sources import Source

SOURCE = Source(
    id="fonte-teste",
    titulo="Manual de teste",
    autores=["Fulano"],
    ano=2020,
    unidade="Unidade Teste",
    tipo="folder",
    temas=["manejo"],
    pagina_item="https://exemplo.invalid/item",
    pdf="https://exemplo.invalid/item.pdf",
    licenca="CC BY-NC-ND 4.0",
)


def _make_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Manejo do açaizal", fontsize=18)
    page.insert_text(
        (72, 110), "Texto do corpo sobre o manejo das touceiras no açaizal", fontsize=11
    )
    page.insert_text((72, 126), "com mais uma linha de corpo para formar o parágrafo.", fontsize=11)
    page = doc.new_page()
    page.insert_text((72, 72), "Colheita", fontsize=18)
    page.insert_text(
        (72, 110), "Os cachos são colhidos quando os frutos estão maduros.", fontsize=11
    )
    doc.save(path)
    doc.close()


def test_extract_blocks_tracks_section_and_page(tmp_path):
    pdf = tmp_path / "manual.pdf"
    _make_pdf(pdf)

    blocks = extract_blocks(pdf)

    assert [(b.page, b.section) for b in blocks] == [(1, "Manejo do açaizal"), (2, "Colheita")]
    assert "touceiras" in blocks[0].text
    assert "Colheita" not in blocks[1].text  # o título não vaza para o corpo


def test_chunks_carry_metadata_and_section():
    blocks = [PageBlock(4, "Desbaste", "Texto longo o bastante sobre desbaste de estipes. " * 5)]

    docs = chunk_blocks(blocks, SOURCE, chunk_size=200, chunk_overlap=20)

    assert docs, "deveria gerar trechos"
    first = docs[0]
    assert first.page_content.startswith("Desbaste\n")
    assert first.metadata["source_id"] == "fonte-teste"
    assert first.metadata["page"] == 4
    assert first.metadata["url"] == "https://exemplo.invalid/item"
    assert len({d.metadata["chunk_id"] for d in docs}) == len(docs)


def test_short_fragments_are_dropped():
    blocks = [PageBlock(1, "Rodapé", "p. 12")]
    assert chunk_blocks(blocks, SOURCE) == []


def test_chunk_id_is_stable():
    assert chunk_id("a", 1, "texto") == chunk_id("a", 1, "texto")
    assert chunk_id("a", 1, "texto") != chunk_id("a", 2, "texto")
