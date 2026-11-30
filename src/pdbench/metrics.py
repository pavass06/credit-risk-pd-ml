"""Métriques communes : UNE seule implémentation pour tous les modèles.

Les cinq axes du protocole (Meeting_1) :
1. Discrimination : AUC, Gini, KS, AUC-PR
2. Calibration    : Brier, log-loss, ECE, pente/constante de calibration
3. Robustesse     : AUC par période du test, PSI train -> test, IC bootstrap
4. Explicabilité  : voir models/*.explain (coefficients, contributions SHAP)
5. Incertitude    : largeur des intervalles de PD (modèles bayésiens)

Plus les métriques « métier » à seuil (précision, rappel, F2, coût) avec un
seuil choisi sur la VALIDATION puis appliqué tel quel au test.
Le calcul vectorisé de toutes les matrices de confusion reprend le code de
Victorien (Clean_LGBM.ipynb).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Discrimination
# ---------------------------------------------------------------------------
def ks_statistic(y, p) -> float:
    """Écart maximal entre les fonctions de répartition des scores des bons
    et des mauvais payeurs (= max(TPR - FPR))."""
    y, p = np.asarray(y), np.asarray(p)
    thr, tp, fp, fn, tn = confusion_curve(y, p)
    tpr = tp / max(tp[-1] + fn[-1], 1)
    fpr = fp / max(fp[-1] + tn[-1], 1)
    return float(np.max(tpr - fpr))


def discrimination(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, p),
            "pr_auc": average_precision_score(y, p)}


# ---------------------------------------------------------------------------
# 2. Calibration
# ---------------------------------------------------------------------------
def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """PD moyenne prédite vs taux de défaut observé par classe de risque
    (déciles de PD). Un modèle calibré suit la diagonale."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return (df.groupby("bin")
              .agg(pd_pred=("p", "mean"), default_rate=("y", "mean"), n=("y", "size"))
              .reset_index())


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = reliability_table(y, p, n_bins)
    return float(np.sum(t["n"] * (t["pd_pred"] - t["default_rate"]).abs()) / t["n"].sum())


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Régression logistique de y sur logit(p). Idéal : pente 1, constante 0.
    Pente < 1 : PD trop extrêmes (sur-apprentissage) ; > 1 : trop prudentes."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, np.asarray(y))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibration(y, p) -> dict:
    slope, intercept = calibration_slope_intercept(y, p)
    p_clip = np.clip(p, EPS, 1 - EPS)
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p_clip, labels=[0, 1]),
            "ece": expected_calibration_error(y, p), "calib_slope": slope,
            "calib_intercept": intercept, "mean_pd": float(np.mean(p)),
            "observed_rate": float(np.mean(y))}


# ---------------------------------------------------------------------------
# Métriques à seuil (vectorisées sur tous les seuils)
# ---------------------------------------------------------------------------
def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, 0.0)


def confusion_curve(y, p):
    """(seuils, tp, fp, fn, tn) pour chaque seuil distinct (défaut prédit si p >= seuil)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="mergesort")
    y_s, p_s = y[order], p[order]
    tp, fp = np.cumsum(y_s), np.cumsum(1 - y_s)
    last = np.r_[np.where(np.diff(p_s) != 0)[0], len(p_s) - 1]
    tp, fp, thr = tp[last], fp[last], p_s[last]
    pos, neg = y.sum(), len(y) - y.sum()
    return thr, tp, fp, pos - tp, neg - fp


def _threshold_fn(name: str, cost_fn: float, cost_fp: float):
    base = {
        "precision": lambda tp, fp, fn, tn: _div(tp, tp + fp),
        "recall": lambda tp, fp, fn, tn: _div(tp, tp + fn),
        "specificity": lambda tp, fp, fn, tn: _div(tn, tn + fp),
        "accuracy": lambda tp, fp, fn, tn: _div(tp + tn, tp + fp + fn + tn),
        "balanced_accuracy": lambda tp, fp, fn, tn: (_div(tp, tp + fn) + _div(tn, tn + fp)) / 2,
        "cost": lambda tp, fp, fn, tn: _div(fn * cost_fn + fp * cost_fp, tp + fp + fn + tn),
    }
    if name in base:
        return base[name]
    m = re.fullmatch(r"f(\d+(?:\.\d+)?)", name)
    if m:
        b2 = float(m.group(1)) ** 2
        return lambda tp, fp, fn, tn: _div((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp)
    raise ValueError(f"Métrique à seuil inconnue : {name} (ex. f1, f2, cost, recall)")


def best_threshold(y, p, metric: str = "f2", cost_fn: float = 10.0,
                   cost_fp: float = 1.0) -> float:
    """Seuil qui optimise `metric` (à calculer sur la VALIDATION)."""
    f = _threshold_fn(metric, cost_fn, cost_fp)
    thr, tp, fp, fn, tn = confusion_curve(y, p)
    values = np.asarray(f(tp, fp, fn, tn), dtype=float)
    i = int(np.argmin(values) if metric == "cost" else np.argmax(values))
    return float(thr[i])


def threshold_metrics(y, p, thr: float, cost_fn: float = 10.0, cost_fp: float = 1.0) -> dict:
    y, pred = np.asarray(y), np.asarray(p) >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    out = {"threshold": float(thr)}
    for name in ["precision", "recall", "specificity", "f1", "f2", "cost"]:
        out[name] = float(_threshold_fn(name, cost_fn, cost_fp)(tp, fp, fn, tn))
    out.update(tp=tp, fp=fp, fn=fn, tn=tn)
    return out


# ---------------------------------------------------------------------------
# 3. Robustesse
# ---------------------------------------------------------------------------
def psi(expected, actual, n_bins: int = 10) -> float:
    """Population Stability Index entre deux distributions de PD.
    < 0,1 stable ; 0,1-0,25 à surveiller ; > 0,25 dérive significative."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def by_period(y, p, dates, freq: str = "YE") -> pd.DataFrame:
    """AUC et calibration par période du test (stabilité dans le temps)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p),
                       "period": pd.to_datetime(dates).dt.to_period(freq[0])})
    rows = []
    for period, g in df.groupby("period"):
        if g["y"].nunique() == 2 and len(g) >= 50:
            rows.append({"period": str(period), "n": len(g), "auc": roc_auc_score(g["y"], g["p"]),
                         "mean_pd": g["p"].mean(), "default_rate": g["y"].mean()})
    return pd.DataFrame(rows)


def bootstrap_ci(y, p, n_boot: int = 200, level: float = 0.95, seed: int = 0) -> dict:
    """Intervalles de confiance bootstrap de l'AUC et du Brier sur le test :
    deux modèles dont les IC se chevauchent largement ne sont pas départagés."""
    if n_boot <= 0:
        return {}
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs, briers = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        aucs.append(roc_auc_score(y[i], p[i]))
        briers.append(brier_score_loss(y[i], p[i]))
    a = (1 - level) / 2
    return {"auc_ci": [float(np.quantile(aucs, a)), float(np.quantile(aucs, 1 - a))],
            "brier_ci": [float(np.quantile(briers, a)), float(np.quantile(briers, 1 - a))]}


# ---------------------------------------------------------------------------
# 5. Incertitude
# ---------------------------------------------------------------------------
def interval_metrics(y, lo, hi, n_bins: int = 5) -> dict:
    """Largeur moyenne des intervalles de PD, et part des classes de risque dont
    le taux de défaut observé tombe dans l'intervalle moyen de la classe."""
    lo, hi, y = np.asarray(lo), np.asarray(hi), np.asarray(y)
    mid = (lo + hi) / 2
    q = pd.qcut(pd.Series(mid).rank(method="first"), n_bins, labels=False).to_numpy()
    covered = [lo[q == k].mean() <= y[q == k].mean() <= hi[q == k].mean() for k in range(n_bins)]
    return {"interval_width_mean": float(np.mean(hi - lo)),
            "interval_bin_coverage": float(np.mean(covered))}


def evaluate(y, p) -> dict:
    """Discrimination + calibration (sans seuil)."""
    return {**discrimination(y, p), **calibration(y, p)}
