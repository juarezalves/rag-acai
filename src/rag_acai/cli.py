"""Linha de comando: baixar, indexar, perguntar, avaliar e servir a API."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from rag_acai.config import PROJECT_ROOT, get_settings


def _baixar(args: argparse.Namespace) -> int:
    from rag_acai.ingest.download import download_all

    s = get_settings()
    status = download_all(s.sources_file, s.raw_dir, force=args.force)
    for source_id, st in status.items():
        print(f"{st:>14}  {source_id}")
    return 0 if all(not v.startswith("erro") for v in status.values()) else 1


def _indexar(_: argparse.Namespace) -> int:
    from rag_acai.service import ingest

    per_source = ingest()
    for source_id, n in per_source.items():
        print(f"{n:>5} trechos  {source_id}")
    print(f"{sum(per_source.values())} trechos indexados")
    return 0


def _perguntar(args: argparse.Namespace) -> int:
    from rag_acai.service import ask

    result = ask(" ".join(args.pergunta))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(result["resposta"])
    for f in result["fontes"]:
        print(
            f"  [{f['number']}] {f['title']} ({f['unit']}, {f['year'] or 's.d.'}), p. {f['page']}"
        )
    return 0


def _avaliar(args: argparse.Namespace) -> int:
    from rag_acai.evaluation.run import ragas_scores, run_eval
    from rag_acai.service import get_graph, make_index, make_llm

    out = run_eval(
        get_graph(), PROJECT_ROOT / "eval" / "perguntas.yaml", PROJECT_ROOT / "eval" / "resultados"
    )
    summary = out["summary"]
    if args.ragas:
        s = get_settings()
        summary |= ragas_scores(out["results"], make_llm(s), make_index(s).dense)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _medir(args: argparse.Namespace) -> int:
    import gc
    from datetime import datetime

    from rag_acai.evaluation.bench import (
        DENSE_CONFIG_NAME,
        NO_RERANKER,
        BenchConfig,
        bench_sweep,
        suggest_dense_threshold,
        to_markdown,
    )
    from rag_acai.evaluation.dataset import load_dataset
    from rag_acai.retrieval.query_expansion import Glossary
    from rag_acai.retrieval.rerank import DenseScoreGate, FastEmbedReranker, RerankerGate
    from rag_acai.service import make_index

    s = get_settings()
    items = load_dataset(PROJECT_ROOT / "eval" / "perguntas.yaml")
    if args.limite:
        items = items[: args.limite]
    index = make_index(s)
    glossary = Glossary.from_yaml(s.glossary_file)

    def numbers(text: str, kind=int) -> list:
        return [kind(x) for x in text.split(",") if x.strip()]

    candidates = numbers(args.candidatos) or [s.rerank_candidates]
    max_chars = numbers(args.max_chars) or [s.rerank_max_chars]
    threads: list[int | None] = numbers(args.threads) or [s.reranker_threads]
    dense_thresholds = numbers(args.limiares_densos, float) or [s.min_dense_score]
    gate_ks = numbers(args.porteiro)
    rerank_thresholds = numbers(args.limiares_reranker, float) or sorted(
        {s.gate_min_relevance, s.min_relevance}
    )

    def run(config: BenchConfig, thresholds: list[float]) -> None:
        new_rows, new_misses = bench_sweep(
            index, glossary, config, items, thresholds, s.retrieve_k, s.rerank_top_n
        )
        for row in new_rows:
            print(json.dumps(row, ensure_ascii=False), flush=True)
        rows.extend(new_rows)
        misses.extend(new_misses)

    rows: list[dict] = []
    misses: list[dict] = []
    for model in (m.strip() for m in args.rerankers.split(",") if m.strip()):
        if model == NO_RERANKER:
            config = BenchConfig(DENSE_CONFIG_NAME, DenseScoreGate(), s.rerank_candidates)
            run(config, dense_thresholds)
            continue
        for n_threads in threads:
            reranker = FastEmbedReranker(model, batch_size=s.rerank_batch_size, threads=n_threads)
            for chars in max_chars:
                reranker.max_chars = chars
                for k in gate_ks:
                    gate = RerankerGate(reranker, k)
                    name = f"porteiro {k}: {model}"
                    config = BenchConfig(
                        name, gate, s.rerank_candidates, 0.0, chars, n_threads or "padrão"
                    )
                    run(config, rerank_thresholds)
                for n in candidates if args.completo else []:
                    config = BenchConfig(model, reranker, n, 0.0, chars, n_threads or "padrão")
                    run(config, rerank_thresholds)
            del reranker  # libera a memória antes de carregar o próximo modelo
            gc.collect()

    table = to_markdown(rows)
    best = suggest_dense_threshold(rows, DENSE_CONFIG_NAME)
    if best:
        table += (
            f"\n\nLimiar denso sugerido: MIN_DENSE_SCORE={best['limiar']} "
            f"(hit@k {best['hit_at_k']}, abstenção fora {best['abstencao_fora']})."
        )
    print("\n" + table)
    out = PROJECT_ROOT / "eval" / "resultados"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"latencia-{stamp}.md").write_text(table + "\n", encoding="utf-8")
    # Quais perguntas cada configuração recusou dentro do escopo ou respondeu fora dele.
    (out / f"latencia-{stamp}-erros.json").write_text(
        json.dumps(misses, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nPerguntas erradas por configuração: {out / f'latencia-{stamp}-erros.json'}")
    return 0


def _servir(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag_acai.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="rag-acai", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("baixar", help="baixa os PDFs da Embrapa listados em data/sources.yaml")
    p.add_argument("--force", action="store_true", help="baixa de novo mesmo se já existir")
    p.set_defaults(func=_baixar)

    p = sub.add_parser("indexar", help="extrai, divide e indexa os PDFs no Qdrant")
    p.set_defaults(func=_indexar)

    p = sub.add_parser("perguntar", help="faz uma pergunta pelo terminal")
    p.add_argument("pergunta", nargs="+")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_perguntar)

    p = sub.add_parser("avaliar", help="roda eval/perguntas.yaml e grava o relatório")
    p.add_argument("--ragas", action="store_true", help="inclui fidelidade e relevância com Ragas")
    p.set_defaults(func=_avaliar)

    p = sub.add_parser(
        "medir", help="compara rerankers em tempo e qualidade da busca, sem chamar o LLM"
    )
    p.add_argument(
        "--rerankers",
        default="nenhum,BAAI/bge-reranker-v2-m3-int8",
        help="modelos separados por vírgula; 'nenhum' usa a ordem do RRF com limiar denso",
    )
    p.add_argument(
        "--porteiro", default="1,2,3", help="trechos que o reranker pontua no modo porteiro"
    )
    p.add_argument(
        "--completo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="inclui o rerank completo (use --no-completo para pular)",
    )
    p.add_argument("--candidatos", default="", help="candidatos do rerank completo, ex.: 6,8,12")
    p.add_argument("--max-chars", default="", help="corte de cada trecho antes do reranker")
    p.add_argument("--threads", default="", help="threads do reranker, ex.: 2,4,8")
    p.add_argument(
        "--limiares-reranker",
        default="0.02,0.05,0.1,0.3",
        help="limiares do score do reranker (0..1), testados numa só passada",
    )
    p.add_argument(
        "--limiares-densos",
        default="0.82,0.84,0.86",
        help="limiares de cosseno testados sem reranker",
    )
    p.add_argument("--limite", type=int, default=0, help="usa só as N primeiras perguntas")
    p.set_defaults(func=_medir)

    p = sub.add_parser("servir", help="sobe a API FastAPI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_servir)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
