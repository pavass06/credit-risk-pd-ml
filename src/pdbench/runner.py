"""Une expérience = (dataset, modèle) passé dans le MÊME protocole.

    from pdbench import run
    res = run("german", "logit_l2")

Étapes : chargement -> découpage -> sélection de colonnes (train) ->
prétraitement (appris sur train) -> fit (early stopping sur val) ->
seuil choisi sur val -> évaluation unique sur test -> sauvegarde JSON.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pdbench import metrics as M
from pdbench.config import RESULTS_DIR, SEED
from pdbench.data import TARGET, load_dataset
from pdbench.models import get_model
from pdbench.preprocessing import make_preprocessor, select_columns, to_model_input
from pdbench.split import make_splits


def run(dataset: str, model: str, params: dict | None = None, split: str = "auto",
        threshold_metric: str = "f2", cost_fn: float = 10.0, cost_fp: float = 1.0,
        max_rows: int | None = None, n_boot: int = 200, drop_sensitive: bool = True,
        dataset_kwargs: dict | None = None, tag: str | None = None, save: bool = True,
        results_dir: Path | None = None, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()

    ds = load_dataset(dataset, **(dataset_kwargs or {}))
    if max_rows and len(ds.df) > max_rows:
        ds.df = ds.df.sample(max_rows, random_state=SEED).sort_index()
    splits = make_splits(ds, strategy=split)
    log(f"[{dataset}] {len(ds.df):,} lignes | défaut {ds.default_rate:.1%} | "
        f"split {splits.strategy} {len(splits.train):,}/{len(splits.val):,}/{len(splits.test):,}")

    mdl = get_model(model, **(params or {}))
    num, cat, dropped = select_columns(splits.train, ds.feature_cols(drop_sensitive))
    ct = make_preprocessor(mdl.preprocessing, num, cat)
    X_tr = to_model_input(ct, splits.train[num + cat], fit=True)
    X_va = to_model_input(ct, splits.val[num + cat])
    X_te = to_model_input(ct, splits.test[num + cat])
    y_tr, y_va, y_te = (s[TARGET].to_numpy() for s in (splits.train, splits.val, splits.test))

    use_groups = mdl.uses_groups and ds.group_col is not None
    g = {k: (s[ds.group_col].astype(str).to_numpy() if use_groups else None)
         for k, s in [("tr", splits.train), ("va", splits.val), ("te", splits.test)]}

    t_fit = time.time()
    mdl.fit(X_tr, y_tr, X_va, y_va, groups=g["tr"], groups_val=g["va"])
    fit_time = time.time() - t_fit
    p_tr = mdl.predict_proba(X_tr, groups=g["tr"])
    p_va = mdl.predict_proba(X_va, groups=g["va"])
    p_te = mdl.predict_proba(X_te, groups=g["te"])

    # Seuil choisi sur la validation, appliqué tel quel au test
    thr = M.best_threshold(y_va, p_va, threshold_metric, cost_fn, cost_fp)
    result = {
        "dataset": dataset, "model": model, "tag": tag,
        "params": _jsonable(getattr(mdl, "best_params_", mdl.get_params())),
        "data": {**ds.summary(), "n_features_used": X_tr.shape[1], "dropped_cols": dropped},
        "split": splits.summary(),
        "threshold_metric": threshold_metric, "cost_fn": cost_fn, "cost_fp": cost_fp,
        "test": {**M.evaluate(y_te, p_te), **M.threshold_metrics(y_te, p_te, thr, cost_fn, cost_fp),
                 **M.bootstrap_ci(y_te, p_te, n_boot)},
        "val": M.evaluate(y_va, p_va),
        "train": {"auc": M.discrimination(y_tr, p_tr)["auc"]},  # écart train/test = sur-apprentissage
        "robustness": {"psi_train_test": M.psi(p_tr, p_te)},
        "fit_time_s": round(fit_time, 2),
    }
    if ds.date_col and splits.strategy == "temporal":
        per = M.by_period(y_te, p_te, splits.test[ds.date_col])
        if len(per):
            result["robustness"]["auc_by_period"] = per.to_dict(orient="records")
            result["robustness"]["auc_period_std"] = float(per["auc"].std(ddof=0))
    interval = mdl.predict_interval(X_te, groups=g["te"])
    if interval is not None:
        result["uncertainty"] = M.interval_metrics(y_te, *interval)
    if hasattr(mdl, "diagnostics"):
        result["diagnostics"] = mdl.diagnostics()
    imp = mdl.explain(X_te.sample(min(len(X_te), 5000), random_state=SEED))
    if imp is not None:
        result["top_features"] = {k: float(v) for k, v in imp.head(20).items()}
    result["meta"] = _meta(time.time() - t0)

    t = result["test"]
    log(f"[{dataset} | {model}] AUC {t['auc']:.4f} (IC {_fmt_ci(t.get('auc_ci'))}) | "
        f"Gini {t['gini']:.3f} | KS {t['ks']:.3f} | Brier {t['brier']:.4f} | "
        f"ECE {t['ece']:.4f} | {threshold_metric} seuil {thr:.3f} -> "
        f"rappel {t['recall']:.2f}, précision {t['precision']:.2f}")

    if save:
        out = (results_dir or RESULTS_DIR) / dataset
        out.mkdir(parents=True, exist_ok=True)
        stem = model + (f"__{tag}" if tag else "")
        (out / f"{stem}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        preds = pd.DataFrame({"y": y_te, "pd": p_te})
        if interval is not None:
            preds["pd_lo"], preds["pd_hi"] = interval
        (out / "preds").mkdir(exist_ok=True)
        preds.to_csv(out / "preds" / f"{stem}.csv.gz", index=False)
        log(f"-> {out / (stem + '.json')}")
    result["_objects"] = {"model": mdl, "preprocessor": ct, "p_test": p_te, "y_test": y_te}
    return result


def _fmt_ci(ci):
    return f"{ci[0]:.3f}-{ci[1]:.3f}" if ci else "n/a"


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer, np.floating)):
            v = v.item()
        out[k] = v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)
    return out


def _meta(duration: float) -> dict:
    import sklearn

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    versions = {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__}
    for lib in ["lightgbm", "xgboost", "pymc", "tabpfn"]:
        try:
            versions[lib] = __import__(lib).__version__
        except Exception:
            pass
    return {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_s": round(duration, 2), "git_commit": commit, "seed": SEED,
            "versions": versions}
