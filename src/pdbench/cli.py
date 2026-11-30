"""Ligne de commande.

    pdbench datasets                         # liste des datasets et disponibilité
    pdbench models                           # liste des modèles
    pdbench run -d german -m logit logit_l2 lgbm
    pdbench run -d lending_club -m lgbm --max-rows 200000 --param n_trials=30
    pdbench benchmark                        # results/benchmark.md + .csv
    pdbench plot -d german                   # ROC + fiabilité
"""

from __future__ import annotations

import argparse
import ast
import sys

from pdbench.data import DATASETS, DataNotFoundError, load_dataset
from pdbench.models import list_models


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdbench", description="Benchmark PD — projet EY QAS")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("datasets", help="liste les datasets et indique ceux présents en local")
    sub.add_parser("models", help="liste les modèles disponibles")

    r = sub.add_parser("run", help="entraîne et évalue un ou plusieurs modèles")
    r.add_argument("-d", "--dataset", required=True, choices=list(DATASETS))
    r.add_argument("-m", "--models", nargs="+", required=True)
    r.add_argument("--split", default="auto", choices=["auto", "temporal", "stratified"])
    r.add_argument("--threshold-metric", default="f2",
                   help="métrique pour choisir le seuil sur la validation (f1, f2, cost...)")
    r.add_argument("--cost-fn", type=float, default=10.0, help="coût d'un défaut non détecté")
    r.add_argument("--cost-fp", type=float, default=1.0, help="coût d'un bon client refusé")
    r.add_argument("--max-rows", type=int, default=None, help="sous-échantillon (dev rapide)")
    r.add_argument("--n-boot", type=int, default=200, help="tirages bootstrap pour les IC")
    r.add_argument("--keep-sensitive", action="store_true",
                   help="garder les variables sensibles (déconseillé)")
    r.add_argument("--param", action="append", default=[],
                   help="hyperparamètre du modèle, ex. --param n_trials=30")
    r.add_argument("--tag", default=None, help="suffixe du fichier de résultat (variante)")

    sub.add_parser("benchmark", help="agrège results/*/*.json en un tableau")
    p = sub.add_parser("plot", help="ROC + diagramme de fiabilité d'un dataset")
    p.add_argument("-d", "--dataset", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "datasets":
        for name in DATASETS:
            try:
                ds = load_dataset(name) if name in {"synthetic"} else None
                status = "OK" if ds else _available(name)
            except Exception as e:  # pragma: no cover
                status = f"erreur : {e}"
            print(f"{name:14s} {status}")
        return 0

    if args.cmd == "models":
        print("\n".join(list_models()))
        return 0

    if args.cmd == "run":
        from pdbench.runner import run

        params = _parse_params(args.param)
        for m in args.models:
            try:
                run(args.dataset, m, params=params, split=args.split,
                    threshold_metric=args.threshold_metric, cost_fn=args.cost_fn,
                    cost_fp=args.cost_fp, max_rows=args.max_rows, n_boot=args.n_boot,
                    drop_sensitive=not args.keep_sensitive, tag=args.tag)
            except DataNotFoundError as e:
                print(f"Données manquantes :\n{e}", file=sys.stderr)
                return 2
            except ImportError as e:
                print(f"[{m}] dépendance manquante ({e.name}). Installer : "
                      f'pip install -e ".[trees]" / ".[bayes]" / ".[tabpfn]"', file=sys.stderr)
                return 3
        return 0

    if args.cmd == "benchmark":
        from pdbench.reporting import write_benchmark

        df = write_benchmark()
        print(df.to_string(index=False) if len(df) else "Aucun résultat dans results/")
        return 0

    if args.cmd == "plot":
        from pdbench.reporting import plot_dataset

        print(plot_dataset(args.dataset))
        return 0
    return 1


def _available(name: str) -> str:
    from pdbench.config import DATA_DIR

    folder = DATA_DIR / name
    return "présent" if folder.exists() and any(folder.iterdir()) else f"absent ({folder})"


if __name__ == "__main__":
    raise SystemExit(main())
