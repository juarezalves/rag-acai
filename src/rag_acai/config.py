"""Configuração lida de variáveis de ambiente (ou de um arquivo .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Dados
    sources_file: Path = PROJECT_ROOT / "data" / "sources.yaml"
    glossary_file: Path = PROJECT_ROOT / "data" / "glossario.yaml"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"

    # Qdrant: sem QDRANT_URL usa o modo embutido, gravando em qdrant_path.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    collection: str = "manejo_acai"

    # Modelos locais (ONNX via fastembed, sem GPU e sem chave de API)
    dense_model: str = "intfloat/multilingual-e5-large"
    sparse_model: str = "Qdrant/bm25"
    sparse_language: str = "portuguese"
    # Reranker. Na medição em CPU, a ordem da fusão RRF achou a fonte certa em mais perguntas
    # que o reranker, mas só o reranker separou bem as perguntas fora do escopo. Por isso o
    # padrão é o modo "porteiro": a ordem é a do RRF, e o reranker pontua só os GATE_K
    # primeiros trechos para decidir se responde. "completo" reordena RERANK_CANDIDATES
    # trechos (mais lento). RERANKER_MODEL=nenhum desliga e usa o limiar no cosseno denso.
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    reranker_mode: Literal["porteiro", "completo"] = "porteiro"
    # 3 trechos: 1,0 s p50 e 1,5 s p95 no notebook de referência, respondendo 83% das
    # perguntas do escopo e recusando 90% das de fora (1 trecho: 0,3 s e 75%; 2: 0,6 s e 78%).
    gate_k: int = 3
    # 4 threads foi o mais rápido no notebook de referência: 2,6 s, contra 4,4 s com 2
    # e 3,3 s com 8.
    reranker_threads: int | None = 4
    # Threads do onnxruntime do modelo denso. Vazio deixa o padrão (todos os núcleos).
    onnx_threads: int | None = None

    # Chunking
    chunk_size: int = 1200
    chunk_overlap: int = 150

    # Busca
    retrieve_k: int = 30
    # Quantos dos candidatos fundidos por RRF vão para o reranker. O custo do cross-encoder
    # cresce linearmente com esse número: no notebook de referência, cada par pergunta-trecho
    # custou cerca de 0,35 s, e passar de 12 para 20 candidatos não mudou o hit@k.
    rerank_candidates: int = 8
    # Corta cada trecho antes do reranker; o começo já traz a seção e o assunto principal.
    rerank_max_chars: int = 600
    rerank_batch_size: int = 8
    rerank_top_n: int = 5
    # Limiar do rerank completo: score do cross-encoder normalizado para 0..1 (sigmoide).
    min_relevance: float = 0.3
    # Limiar do porteiro. Com só 3 trechos pontuados, 0,05 respondeu 94% das perguntas do
    # escopo e recusou 90% das de fora no notebook de referência; 0,3 respondia só 83%. As
    # perguntas sem relação recebem notas perto de zero, então o limiar baixo ainda separa.
    gate_min_relevance: float = 0.05
    # Limiar de relevância sem reranker: cosseno entre pergunta e trecho no modelo denso.
    # Calibre com `rag-acai medir`, que sugere o valor que melhor equilibra hit@k e abstenção.
    min_dense_score: float = 0.80
    # Reescrita da pergunta pelo LLM quando nada passa do limiar. Na avaliação completa ela
    # recuperou 2 perguntas do escopo (hit@k 0,944 com, 0,889 sem), mas sem trava deixou
    # passar um pedido fora do tema (f10). Agora o prompt dela responde FORA para pergunta
    # fora do tema ou que tenta mudar as regras, e o grafo recusa direto.
    max_rewrites: int = 1

    @property
    def uses_reranker(self) -> bool:
        return self.reranker_model.strip().lower() not in ("", "nenhum", "none")

    # LLM no formato "provedor:modelo" do init_chat_model do LangChain,
    # por exemplo "openai:gpt-4.1-mini", "anthropic:claude-haiku-4-5" ou "ollama:qwen2.5:7b".
    llm_model: str | None = None
    llm_temperature: float = 0.0


@lru_cache
def get_settings() -> Settings:
    # Exporta o .env para o ambiente: as chaves dos provedores (OPENAI_API_KEY etc.)
    # são lidas pelos SDKs direto de os.environ, não pelo Settings.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()
