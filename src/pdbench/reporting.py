"""Tableau de benchmark et graphiques à partir des résultats sauvegardés."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pdbench import metrics as M
from pdbench.config import RESULTS_DIR

COLUMNS = ["dataset", "model", "auc", "auc_ci", "gini", "ks", "pr_auc", "brier", "ece",
           "calib_slope", "threshold", "recall", "precision", "f2", "psi_train_test",
           "auc_period_std", "interval_width_mean", "fit_time_s", "split", "git_commit"]


def collect(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(results_dir).glob("*/*.json")):
        r = json.loads(f.read_text())
        t = r["test"]
        ci = t.get("auc_ci")
        rows.append({
            "dataset": r["dataset"],
            "model": r["model"] + (f"__{r['tag']}" if r.get("tag") else ""),
            **{k: t.get(k) for k in ["auc", "gini", "ks", "pr_auc", "brier", "ece",
                                     "calib_slope", "threshold", "recall", "precision", "f2"]},
            "auc_ci": f"[{ci[0]:.3f}; {ci[1]:.3f}]" if ci else "",
            "psi_train_test": r.get("robustness", {}).get("psi_train_test"),
            "auc_period_std": r.get("robustness", {}).get("auc_period_std"),
            "interval_width_mean": r.get("uncertainty", {}).get("interval_width_mean"),
            "fit_time_s": r.get("fit_time_s"),
            "split": r["split"]["strategy"],
            "git_commit": r.get("meta", {}).get("git_commit"),
        })
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)[COLUMNS]
    return df.sort_values(["dataset", "auc"], ascending=[True, False]).reset_index(drop=True)


def write_benchmark(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    df = collect(results_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "benchmark.csv", index=False)
    lines = ["# Benchmark PD", "",
             "Généré par `pdbench benchmark`. Métriques sur l'échantillon de test ; "
             "seuil choisi sur la validation.", ""]
    show = ["model", "auc", "auc_ci", "gini", "ks", "brier", "ece", "calib_slope", "recall",
            "precision", "psi_train_test", "interval_width_mean"]
    for name, g in df.groupby("dataset"):
        lines += [f"## {name} (split {g['split'].iloc[0]})", "", _md_table(g[show]), ""]
    (results_dir / "benchmark.md").write_text("\n".join(lines))
    return df


def _md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def plot_dataset(dataset: str, results_dir: Path = RESULTS_DIR, out: Path | None = None):
    """Courbes ROC + diagramme de fiabilité de tous les modèles d'un dataset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    files = sorted((Path(results_dir) / dataset / "preds").glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"Aucune prédiction pour {dataset} : lancer `pdbench run` d'abord")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    hi = 0.0
    for f in files:
        name = f.name.removesuffix(".csv.gz")
        d = pd.read_csv(f)
        fpr, tpr, _ = roc_curve(d["y"], d["pd"])
        ax1.plot(fpr, tpr, label=f"{name} (AUC {M.discrimination(d['y'], d['pd'])['auc']:.3f})")
        t = M.reliability_table(d["y"], d["pd"])
        ax2.plot(t["pd_pred"], t["default_rate"], marker="o", label=name)
        hi = max(hi, t["pd_pred"].max(), t["default_rate"].max())
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="ROC (test)")
    ax2.plot([0, hi], [0, hi], "k--", lw=1, label="calibration parfaite")
    ax2.set(xlabel="PD moyenne prédite (décile)", ylabel="Taux de défaut observé",
            title="Fiabilité (test)")
    for a in (ax1, ax2):
        a.legend(fontsize=8)
    fig.suptitle(dataset)
    fig.tight_layout()
    out = out or Path(results_dir) / dataset / f"{dataset}_roc_calibration.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
