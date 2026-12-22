# RAG Açaí: assistente de manejo para produtores da Amazônia

Um assistente que responde dúvidas de manejo de açaí com base nos manuais técnicos
públicos da Embrapa. Cada resposta cita o manual e a página de onde veio. Quando os
manuais não cobrem a pergunta, ele diz que não sabe e indica a assistência técnica.

> Status: MVP só com açaí e só texto. Voz e WhatsApp vêm nas próximas fases (veja o [roteiro](#roteiro)).

## O problema

O Pará produz a maior parte do açaí do Brasil, e boa parte vem de açaizais nativos de
várzea manejados por famílias ribeirinhas. A Embrapa tem décadas de pesquisa sobre
manejo, mudas, colheita e pós-colheita, publicada de graça em PDF. Só que esse
conhecimento está em dezenas de folders, cartilhas e livros técnicos, e a assistência
técnica não chega a todo mundo.

O produtor pergunta do jeito dele ("quantos pés deixo na moita?"). O manual responde
do jeito técnico ("estipes por touceira"). O projeto liga essas duas pontas e, por ser
uma decisão de campo, prefere não responder a responder errado.

## Como funciona

```mermaid
graph TD;
    start([pergunta]) --> retrieve
    retrieve["retrieve<br/>busca híbrida no Qdrant<br/>(vetor denso + BM25, fusão RRF)"] --> rerank
    rerank["rerank<br/>bge-reranker-v2-m3<br/>top 5, score 0..1"] -.->|algum trecho acima do limiar| generate
    rerank -.->|nada relevante, ainda pode tentar| rewrite
    rerank -.->|nada relevante, sem tentativas| abstain
    rewrite["rewrite<br/>LLM troca termo regional por técnico"] --> retrieve
    generate["generate<br/>resposta com citações [n]"] -.->|citou trecho real| fim([resposta + fontes])
    generate -.->|NAO_SEI ou sem citação válida| abstain
    abstain["abstain<br/>'não encontrei nos manuais'"] --> fim
```

1. **Ingestão.** O PyMuPDF extrai o texto de cada PDF e detecta os títulos de seção pelo
   tamanho da fonte. Cada trecho guarda fonte, página e seção.
2. **Busca híbrida.** O Qdrant guarda dois vetores por trecho: um denso multilíngue
   (`multilingual-e5-large`) e um BM25 com stemmer em português. As duas listas são
   fundidas por RRF dentro do próprio Qdrant.
3. **Glossário regional.** Antes da busca por palavra-chave, a pergunta ganha os
   sinônimos de [`data/glossario.yaml`](data/glossario.yaml): "moita" puxa "touceira" e
   "perfilhos". É barato, editável e não depende de LLM.
4. **Reranker.** Um cross-encoder multilíngue (bge-reranker-v2-m3 em INT8) reordena os 8
   primeiros candidatos da fusão e fica com os 5 melhores. O score vai para 0..1, e só passa
   quem fica acima do limiar. Veja [Latência na CPU](#latência-na-cpu) para o porquê desses números.
5. **Resposta com citação.** O LLM só vê os trechos aprovados e cita cada informação
   como `[1]`, `[2]`. Marcadores que não apontam para um trecho real são apagados. Uma
   resposta sem nenhuma citação válida não chega ao produtor.
6. **Abstenção.** Sem trecho relevante, o grafo tenta uma vez reescrever a consulta e,
   se ainda assim não achar, responde que não sabe.

### Decisões de projeto

| Decisão | Por quê |
| --- | --- |
| LangGraph em vez de CrewAI | O fluxo é fixo (buscar, checar, responder ou abster). Um grafo de estados dá controle, novas tentativas e rastreio. Vários agentes com papéis só deixariam um RAG menos previsível. |
| Busca híbrida | Embedding tropeça em nome próprio e termo exato ("Euterpe precatoria", "BRS Pará"). BM25 pega esses casos. |
| Reranker cross-encoder | Contexto menor e mais certo: a resposta melhora e o custo de tokens cai. Também dá o score usado para decidir se há fonte. |
| Reranker em INT8, só nos 8 primeiros | É a etapa mais cara na CPU. A versão quantizada e menos candidatos deixam a pergunta viável num notebook comum, com a medição abaixo. |
| Modelos locais em ONNX (fastembed) | Embeddings, BM25 e reranker rodam em CPU, sem GPU e sem chave. Só a geração usa LLM. |
| Qdrant embutido | Roda gravando em arquivo, sem Docker. Com `QDRANT_URL` usa um servidor. |
| LLM por `init_chat_model` | Troca de provedor só pela variável `LLM_MODEL` (OpenAI, Anthropic, Ollama local etc.). |
| Abster em vez de chutar | Uma dose ou época errada custa safra. Por isso há três travas: limiar do reranker, `NAO_SEI` do modelo e validação de citação. |

## Fontes e licença dos dados

As fontes estão em [`data/sources.yaml`](data/sources.yaml): oito publicações da Embrapa
Amazônia Oriental, Embrapa Amapá e Embrapa Acre, de 2000 a 2023, sobre manejo de
açaizais nativos, produção de mudas, cultivo em terra firme, colheita e pós-colheita.

O repositório Infoteca-e da Embrapa declara seu conteúdo sob **CC BY-NC-ND 4.0**. Por
isso os PDFs **não ficam neste repositório**: o comando `rag-acai baixar` busca cada um
no site oficial da Embrapa, e toda resposta cita autor, unidade, ano e página. O uso é
não comercial. O código está sob licença MIT (veja [LICENSE](LICENSE)).

## Como rodar

Requisitos: Python 3.11+ e uns 3 GB livres para os modelos locais na primeira execução.

```bash
git clone <url-do-repositorio> rag-acai && cd rag-acai
python -m venv .venv && source .venv/bin/activate
pip install -e ".[openai,dev]"        # ou [anthropic], [ollama]
cp .env.example .env                  # defina LLM_MODEL e a chave do provedor

rag-acai baixar                       # baixa os PDFs da Embrapa para data/raw/
rag-acai indexar                      # extrai, divide e indexa no Qdrant
rag-acai perguntar "Quantos pés de açaí deixo em cada touceira?"
rag-acai servir                       # API em http://127.0.0.1:8000/docs
```

Para rodar sem chave de API, use um modelo local com Ollama:
`pip install -e ".[ollama]"` e `LLM_MODEL=ollama:qwen2.5:7b`.

### API

```http
POST /perguntar
{"pergunta": "Como saber se o cacho está no ponto de colher?"}
```

A resposta traz `resposta`, `status` (`answered` ou `abstained`), `fontes` (título,
unidade, ano, página, seção, link e um trecho) e o `score_maximo` do reranker, que
ajuda a calibrar o limiar.

## Avaliação

O conjunto inicial está em [`eval/perguntas.yaml`](eval/perguntas.yaml): 36 perguntas
dentro do escopo, escritas ora em linguagem técnica, ora do jeito do produtor, e 10
fora do escopo (preço de hoje, outra cultura, dose de agrotóxico, injeção de prompt).
Cada pergunta dentro do escopo aponta os manuais onde a resposta deve estar.

```bash
rag-acai avaliar            # métricas sem LLM juiz, com latência por etapa
rag-acai avaliar --ragas    # + fidelidade e relevância com Ragas (pip install -e ".[eval]")
```

| Métrica | O que mede |
| --- | --- |
| `hit_at_k` | A fonte esperada está entre os trechos enviados ao LLM? |
| `mrr` | Em que posição aparece o primeiro trecho da fonte esperada? |
| `taxa_resposta_dentro` | Quantas perguntas dentro do escopo foram respondidas |
| `taxa_abstencao_fora` | Quantas perguntas fora do escopo receberam "não sei" |
| `citacao_na_fonte_esperada` | Das fontes citadas, quantas são as esperadas |
| `latencia_p50_s`, `latencia_p95_s` | Tempo total por pergunta |
| `tempo_p50_<etapa>_s` | Tempo típico de cada etapa do grafo |
| `faithfulness` (Ragas) | A resposta se apoia só no contexto? |
| `answer_relevancy` (Ragas) | A resposta trata da pergunta feita? |

O relatório de cada rodada vai para `eval/resultados/`. Com as chaves do Langfuse no
`.env`, cada pergunta vira um trace com a busca, o rerank e a geração.

**Resultados:** ainda não rodados com os manuais reais. As respostas de referência
estão em branco no YAML de propósito: precisam ser conferidas no manual antes de virar
gabarito.

## Latência na CPU

O reranker é a etapa mais cara do pipeline na CPU. A busca híbrida leva cerca de 0,1 s
por pergunta; o cross-encoder, segundos.

**Ponto de partida.** A primeira versão usava o bge-reranker-v2-m3 em FP32 reordenando 30
trechos por pergunta. Num notebook Windows só com CPU, a avaliação de 46 perguntas passou
de 25 minutos e foi interrompida dentro do reranker. A CPU ficava perto de zero no
Gerenciador de Tarefas, o que sugere falta de RAM: o reranker FP32 (2,3 GB) e o e5-large
(2,2 GB) juntos fazem o Windows usar o disco como memória.

**Primeira rodada: INT8 e menos candidatos.** Medido com `rag-acai medir` no mesmo
notebook, nas 46 perguntas do conjunto de avaliação, com trechos cortados em 900 caracteres:

| Reranker | Candidatos | Busca p50 | Rerank p50 | Rerank p95 | hit@k | MRR | Abstenção fora |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bge-reranker-v2-m3-int8 | 12 | 0,12 s | 4,28 s | 7,53 s | 0,861 | 0,833 | 0,9 |
| bge-reranker-v2-m3-int8 | 20 | 0,14 s | 8,27 s | 12,73 s | 0,861 | 0,847 | 0,9 |
| jina-reranker-v2-base-multilingual | 12 | 0,14 s | 4,00 s | 6,94 s | 0,861 | 0,847 | 0,8 |
| jina-reranker-v2-base-multilingual | 20 | 0,16 s | 7,13 s | 12,50 s | 0,861 | 0,847 | 0,8 |

O que a tabela mostra:

- O tempo do rerank cresce em linha reta com os candidatos: cerca de 0,35 s por par
  pergunta-trecho nesse notebook, com qualquer um dos dois modelos.
- Passar de 12 para 20 candidatos dobra o tempo e não muda o hit@k. Os trechos certos já
  estão no topo da fusão RRF.
- O Jina é só um pouco mais rápido e abstém pior fora do escopo (0,8 contra 0,9). Como a
  abstenção é o que evita resposta errada para o produtor, o INT8 do bge fica como padrão.

**Segunda rodada: 8 candidatos e trechos de 600 caracteres.** Com custo por par constante,
8 candidatos em vez de 12 cortam um terço do tempo, e trechos de 600 em vez de 900
caracteres reduzem o custo de cada par. A meta é ficar perto de 1 a 2 s de rerank por
pergunta nesse notebook, sem perder hit@k nem abstenção. Os números da segunda rodada
entram aqui depois de rodar o comando abaixo.

Tudo é configurável no `.env`:

| Variável | Padrão | Efeito |
| --- | --- | --- |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | O mesmo modelo quantizado: 0,57 GB em vez de 2,27 GB. O score e o limiar `MIN_RELEVANCE` continuam valendo. |
| `RERANK_CANDIDATES` | `8` | Quantos dos 30 candidatos da fusão RRF vão para o reranker. É o que mais pesa no tempo. |
| `RERANK_MAX_CHARS` | `600` | Corte de cada trecho antes do reranker. O começo já traz o título da seção e o assunto. |
| `RERANK_BATCH_SIZE` | `8` | Lotes menores mantêm baixa a memória de trabalho do onnxruntime. |
| `ONNX_THREADS` | vazio | Threads do onnxruntime por modelo. Vazio usa o padrão; vale testar o número de núcleos físicos. |

### Como medir na sua máquina

```bash
rag-acai medir                                        # sem reranker x INT8, 6 e 8 candidatos, 400 e 600 caracteres
rag-acai medir --candidatos 8 --max-chars 600 --threads 2,4,8   # efeito das threads
rag-acai medir --rerankers BAAI/bge-reranker-v2-m3 --candidatos 30 --max-chars 900 --limite 5   # a versão antiga
```

O `medir` roda as perguntas só até o reranker, sem chamar o LLM, e grava em
`eval/resultados/latencia-*.md` uma tabela com tempo de busca e de rerank (p50 e p95),
hit@k, MRR e abstenção fora do escopo para cada configuração. A linha "sem reranker" usa só
a ordem da fusão RRF: mostra quanto o reranker acrescenta em qualidade, mas não consegue
abster, porque o score do RRF não mede relevância.

O `avaliar` também mostra o progresso pergunta a pergunta e registra no resumo a latência
total (p50 e p95) e o p50 de cada etapa do grafo: `retrieve`, `rerank`, `rewrite` e `generate`.

Se a memória ainda apertar, troque o modelo denso por um menor e reindexe:
`DENSE_MODEL=sentence-transformers/paraphrase-multilingual-mpnet-base-v2` e `rag-acai indexar`.

## Testes

```bash
pytest
```

Os testes rodam em menos de um segundo, sem baixar modelo e sem chamar LLM. Usam
embeddings por hashing, um BM25 simplificado, um reranker por sobreposição de palavras
e um LLM falso com respostas fixas, todos em [`tests/conftest.py`](tests/conftest.py).
Cobrem a extração de seções de um PDF gerado no teste, a medição de tempo por etapa, a busca híbrida no Qdrant em
memória, o glossário, todos os caminhos do grafo (responder, reescrever, abster,
bloquear citação inventada), a API e as métricas de avaliação.

## Estrutura

```
data/
  sources.yaml        catálogo das publicações da Embrapa (links, licença)
  glossario.yaml      termos regionais e sinônimos
eval/perguntas.yaml   conjunto de avaliação
src/rag_acai/
  ingest/             download, extração do PDF por seção, chunking
  retrieval/          índice híbrido no Qdrant, encoders, reranker, glossário
  graph/              grafo LangGraph, prompts, validação de citações
  evaluation/         dataset, métricas, execução, Ragas e comparação de rerankers
  service.py          monta as dependências reais a partir do .env
  api.py              FastAPI
  cli.py              baixar, indexar, perguntar, avaliar, medir, servir
tests/
```

## Roteiro

- [x] MVP: açaí, texto, citação e abstenção
- [x] Deixar o reranker viável na CPU de um notebook
- [ ] Rodar a avaliação com os manuais e calibrar `MIN_RELEVANCE`
- [ ] Conferir as respostas de referência e ativar `context_recall` no Ragas
- [ ] Voz: transcrição com Whisper na entrada e síntese de fala na saída
- [ ] Canal: WhatsApp Cloud API chamando `/perguntar`
- [ ] Novas culturas: cacau e castanha-do-brasil, com filtro por cultura nos metadados
