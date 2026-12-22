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

    p = sub.add_parser("servir", help="sobe a API FastAPI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_servir)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
