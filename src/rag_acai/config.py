"""Configuração lida de variáveis de ambiente (ou de um arquivo .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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
    # Versão INT8 do bge-reranker-v2-m3: 0,57 GB em vez de 2,27 GB. Na CPU de um notebook
    # a versão FP32 ocupa tanta memória junto com o e5-large que o Windows passa a usar o
    # disco como memória, e cada pergunta leva dezenas de segundos (veja o README).
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    # Threads do onnxruntime por modelo. Vazio deixa o padrão (todos os núcleos).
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
    # Score do reranker já normalizado para 0..1 (sigmoide). Calibre no conjunto de avaliação.
    min_relevance: float = 0.3
    max_rewrites: int = 1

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
