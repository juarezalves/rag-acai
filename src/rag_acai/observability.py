"""Rastreamento no Langfuse, ligado só quando as chaves estão no ambiente."""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def langfuse_callbacks() -> list:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        log.warning(
            "Chaves do Langfuse definidas, mas o pacote não está instalado: "
            "pip install 'rag-acai[observability]'"
        )
        return []
    return [CallbackHandler()]
