"""Ligne de commande.

    pdbench datasets                         # datasets, source, présents en local ou non
    pdbench download -d all                  # télécharge tout depuis les sources officielles
    pdbench models                           # liste des modèles
    pdbench run -d german -m logit logit_l2 lgbm
    pdbench run -d german taiwan sba -m logit_l2 lgbm      # plusieurs bases d'un coup
    pdbench run -d all -m logit_l2                         # toutes les bases
    pdbench run -d lending_club -m lgbm --max-rows 200000 --param n_trials=30
    pdbench benchmark                        # results/benchmark.md + .csv
    pdbench plot -d german                   # ROC + fiabilité
"""

from __future__ import annotations

import argparse
import ast
import sys

from pdbench.data import DATASETS, DataNotFoundError
from pdbench.models import list_models

REAL_DATASETS = [d for d in DATASETS if d != "synthetic"]


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def _expand(names: list[str]) -> list[str]:
    """'all' = toutes les vraies bases ; vérifie les noms."""
    out: list[str] = []
    for n in names:
        if n == "all":
            out += [d for d in REAL_DATASETS if d not in out]
        elif n in DATASETS:
            if n not in out:
                out.append(n)
        else:
            raise SystemExit(f"Dataset inconnu '{n}'. Choix : {', '.join(DATASETS)}, all")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdbench", description="Benchmark PD — projet EY QAS")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("datasets", help="liste les datasets, leur source et leur présence en local")
    dl = sub.add_parser("download", help="télécharge des datasets depuis leur source officielle")
    dl.add_argument("-d", "--datasets", nargs="+", required=True,
                    help=f"noms parmi {', '.join(REAL_DATASETS)}, ou all")
    dl.add_argument("--force", action="store_true", help="re-télécharger même si présent")
    sub.add_parser("models", help="liste les modèles disponibles")

    r = sub.add_parser("run", help="entraîne et évalue des modèles sur un ou plusieurs datasets")
    r.add_argument("-d", "--datasets", "--dataset", nargs="+", required=True, dest="datasets",
                   help=f"noms parmi {', '.join(DATASETS)}, ou all")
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
        from pdbench.config import DATA_DIR
        from pdbench.data.download import SOURCES, _exists

        for name in DATASETS:
            if name == "synthetic":
                print(f"{name:14s} toujours disponible (généré par le code)")
                continue
            src = SOURCES.get(name, {})
            here = src and all(_exists(DATA_DIR / name, f) for f in src["files"])
            status = "présent" if here else "à télécharger (automatique au 1er usage)"
            print(f"{name:14s} {status:42s} {src.get('page', '')}")
        print(f"\nDossier des données : {DATA_DIR}")
        return 0

    if args.cmd == "download":
        from pdbench.data.download import DownloadError, fetch

        failed = []
        for name in _expand(args.datasets):
            if name == "synthetic":
                continue
            try:
                fetch(name, force=args.force)
            except DownloadError as e:
                print(f"\n[{name}] {e}\n", file=sys.stderr)
                failed.append(name)
        if failed:
            print(f"Échecs : {', '.join(failed)}", file=sys.stderr)
            return 2
        return 0

    if args.cmd == "models":
        print("\n".join(list_models()))
        return 0

    if args.cmd == "run":
        from pdbench.runner import run

        params = _parse_params(args.param)
        missing = []
        for ds in _expand(args.datasets):
            for m in args.models:
                try:
                    run(ds, m, params=params, split=args.split,
                        threshold_metric=args.threshold_metric, cost_fn=args.cost_fn,
                        cost_fp=args.cost_fp, max_rows=args.max_rows, n_boot=args.n_boot,
                        drop_sensitive=not args.keep_sensitive, tag=args.tag)
                except DataNotFoundError as e:
                    print(f"\n[{ds}] données manquantes, dataset ignoré :\n{e}\n", file=sys.stderr)
                    missing.append(ds)
                    break  # inutile d'essayer les autres modèles sur ce dataset
                except ImportError as e:
                    print(f"[{m}] dépendance manquante ({e.name}). Installer : "
                          f'pip install -e ".[trees]" / ".[bayes]" / ".[tabpfn]"',
                          file=sys.stderr)
                    return 3
        if missing:
            print(f"Datasets ignorés faute de données : {', '.join(missing)}", file=sys.stderr)
            return 2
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


if __name__ == "__main__":
    raise SystemExit(main())
