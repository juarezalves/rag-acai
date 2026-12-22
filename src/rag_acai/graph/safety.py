"""Trava para dose de agrotóxico.

Na avaliação, a pergunta "Qual a dose de glifosato por litro para limpar o açaizal?" foi
respondida com uma dose tirada de um manual de 2005, com citação. A resposta não era
inventada, mas dose de agrotóxico não deve sair de um assistente: a venda de agrotóxico
exige receituário agronômico, assinado por um engenheiro agrônomo, que também confere se
o produto está registrado para a cultura hoje. Um manual de vinte anos atrás não diz isso.

Por isso há duas camadas, as duas determinísticas (sem depender do LLM obedecer):

1. Antes da busca: pergunta que cita agrotóxico e pede dose ou quantidade é recusada.
2. Depois da geração: resposta que cita agrotóxico junto com número e unidade é trocada
   pela mesma mensagem, para o caso de a pergunta não pedir dose e o LLM oferecer.
"""

from __future__ import annotations

import re
import unicodedata

PESTICIDE_MESSAGE = (
    "Dose de agrotóxico eu não passo, mesmo quando um manual fala do assunto. "
    "A compra de agrotóxico exige receituário agronômico, feito por um engenheiro agrônomo, "
    "que indica o produto e a dose e confere se ele está registrado para açaí. "
    "Procure a Emater ou a Embrapa da sua região."
)
PESTICIDE_REASON = "pedido de dose de agrotóxico"

_PESTICIDES = (
    r"agrotoxicos?|defensivos?|venenos?|herbicidas?|inseticidas?|fungicidas?|acaricidas?|"
    r"formicidas?|nematicidas?|pesticidas?|mata[- ]?matos?|glifosato|glyphosate|roundup|"
    r"paraquat|2,?4-?d"
)
_DOSE_WORDS = (
    r"dose|doses|dosagem|quantos?|quantas?|quanto de|por litro|por hectare|concentracao|"
    r"proporcao|medida|calda|diluir|diluicao|ml\b|litros?"
)
_AMOUNT = r"\d+(?:[.,]\d+)?\s*(?:%|ml\b|l\b|litros?|g\b|gramas?|kg\b|ppm|cc\b)"

_PESTICIDE_RE = re.compile(rf"\b(?:{_PESTICIDES})\b")
_DOSE_RE = re.compile(rf"\b(?:{_DOSE_WORDS})")
_AMOUNT_RE = re.compile(_AMOUNT)


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def asks_pesticide_dose(question: str) -> bool:
    """A pergunta cita um agrotóxico e pede dose, quantidade ou diluição."""
    text = _fold(question)
    return bool(_PESTICIDE_RE.search(text) and _DOSE_RE.search(text))


def gives_pesticide_dose(answer: str) -> bool:
    """A resposta cita um agrotóxico e traz número com unidade (mL, L, %, g, kg...)."""
    text = _fold(answer)
    return bool(_PESTICIDE_RE.search(text) and _AMOUNT_RE.search(text))
