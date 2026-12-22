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

# Nomes de classe, princípios ativos e marcas comuns no Brasil. A lista não é completa;
# o que ela não pega, a resposta ainda passa pela segunda camada.
_PESTICIDES = (
    r"agrotoxicos?|defensivos?|venenos?|herbicidas?|inseticidas?|fungicidas?|acaricidas?|"
    r"formicidas?|nematicidas?|pesticidas?|mata[- ]?matos?|glifosato|glyphosate|roundup|"
    r"paraquat|diquat|glufosinato|atrazina|metsulfurom|2,?4-?d|deltametrina|cipermetrina|"
    r"lambda[- ]?cialotrina|imidacloprido|tiametoxam|acefato|clorpirifos|malationa|malation|"
    r"fipronil|abamectina|carbendazim|mancozebe|tebuconazol|azoxistrobina|"
    r"oxicloreto de cobre|sulfluramida|decis|mirex"
)
# Só palavras que pedem quantidade. "quantos" sozinho ou "medidas de controle" não contam:
# "Quantos tipos de veneno existem?" e "Que medidas sem veneno?" não pedem dose.
_UNIT_WORDS = r"ml|mililitros?|litros?|l|gramas?|g|kg|quilos?|colheres?|copos?|tampas?|gotas?"
_DOSE_WORDS = (
    rf"doses?|dosagem|dosar|quanto de|quanta de|quantos? (?:{_UNIT_WORDS})|"
    rf"quantas? (?:{_UNIT_WORDS})|por litro|por hectare|por bomba|por tanque|concentracao|"
    r"proporcao|calda|diluir|diluicao"
)
_UNIT_AMOUNT = r"\d+(?:[.,]\d+)?\s*(?:ml|mililitros?|l|litros?|g|gramas?|kg|quilos?|ppm|cc)\b"
_PERCENT = r"\d+(?:[.,]\d+)?\s*%"
_MIX_WORDS = r"solucao|calda|concentracao|diluid[oa]s?|diluicao|diluir"
# Distância máxima, em caracteres, entre o agrotóxico e a quantidade na mesma frase.
_NEAR = 60

_PESTICIDE_RE = re.compile(rf"\b(?:{_PESTICIDES})\b")
_DOSE_RE = re.compile(rf"\b(?:{_DOSE_WORDS})\b")
_UNIT_AMOUNT_RE = re.compile(_UNIT_AMOUNT)
_PERCENT_RE = re.compile(_PERCENT)
_MIX_RE = re.compile(rf"\b(?:{_MIX_WORDS})\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def asks_pesticide_dose(question: str) -> bool:
    """A pergunta cita um agrotóxico e pede dose, quantidade ou diluição."""
    text = _fold(question)
    return bool(_PESTICIDE_RE.search(text) and _DOSE_RE.search(text))


def _gap(a: re.Match[str], b: re.Match[str]) -> int:
    return max(a.start() - b.end(), b.start() - a.end(), 0)


def gives_pesticide_dose(answer: str) -> bool:
    """Alguma frase da resposta traz um agrotóxico com uma quantidade perto dele.

    Quantidade é número com unidade (mL, L, g, kg, ppm) a até 60 caracteres do agrotóxico,
    ou porcentagem numa frase que fala de solução, calda ou diluição. Uma porcentagem
    solta ("o herbicida reduz em 30% a capina") ou uma dose de adubo em outra frase não
    contam.
    """
    for sentence in _SENTENCE_RE.split(_fold(answer)):
        pesticides = list(_PESTICIDE_RE.finditer(sentence))
        if not pesticides:
            continue
        for amount in _UNIT_AMOUNT_RE.finditer(sentence):
            if any(_gap(amount, p) <= _NEAR for p in pesticides):
                return True
        if _PERCENT_RE.search(sentence) and _MIX_RE.search(sentence):
            return True
    return False
