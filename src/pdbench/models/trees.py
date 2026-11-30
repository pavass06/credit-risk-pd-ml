"""Arbres boostés : LightGBM et XGBoost.

Choix par défaut, tirés des essais de l'équipe (Clean_LGBM / Brouillon_Victorien) :
- pas de `class_weight="balanced"` : il déforme les probabilités, or une PD doit
  être calibrée. Le déséquilibre est géré par le choix du seuil, pas par la perte.
- early stopping sur la log-loss de la validation.
- arbres peu profonds et `min_child_samples` élevé : plus stable, plus lisible.
- `n_trials > 0` lance une recherche Optuna des hyperparamètres sur la log-loss
  de validation (métrique lisse ; le seuil métier est choisi après).

L'explicabilité utilise les contributions TreeSHAP natives des deux librairies
(pas besoin du package shap).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from pdbench.config import SEED
from pdbench.models.base import PDModel, register

LGBM_DEFAULT = dict(n_estimators=2000, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.0,
                    reg_lambda=1.0, max_bin=63)
XGB_DEFAULT = dict(n_estimators=2000, learning_rate=0.05, max_depth=4, min_child_weight=5,
                   subsample=0.8, colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0,
                   tree_method="hist")
SEARCH_SPACE = {  # (min, max, échelle log)
    "learning_rate": (0.02, 0.2, True),
    "colsample_bytree": (0.4, 1.0, False),
    "subsample": (0.5, 1.0, False),
    "reg_alpha": (1e-3, 10.0, True),
    "reg_lambda": (1e-3, 100.0, True),
}


def _has_arg(fn, name: str) -> bool:
    import inspect

    return name in inspect.signature(fn).parameters


class _BoostingBase(PDModel):
    preprocessing = "tree"
    default: dict = {}
    complexity: dict = {}  # hyperparamètres de complexité propres à la librairie

    def __init__(self, n_trials: int = 0, early_stopping: int = 100, **params):
        super().__init__(n_trials=n_trials, early_stopping=early_stopping, **params)

    def _hp(self) -> dict:
        hp = {**self.default}
        hp.update({k: v for k, v in self.params.items()
                   if k not in {"n_trials", "early_stopping"}})
        return hp

    def fit(self, X, y, X_val=None, y_val=None, groups=None, groups_val=None):
        if X_val is None:
            raise ValueError(f"{self.name} a besoin d'une validation (early stopping)")
        hp = self._hp()
        if self.params["n_trials"] > 0:
            hp.update(self._tune(X, y, X_val, y_val, hp))
        self.model_ = self._fit_one(hp, X, y, X_val, y_val)
        best_it = getattr(self.model_, "best_iteration_", None) or getattr(
            self.model_, "best_iteration", None)
        self.best_params_ = {**hp, "best_iteration": best_it}
        self.columns_ = list(X.columns)
        return self

    def _tune(self, X, y, X_val, y_val, base) -> dict:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            hp = dict(base)
            for k, (lo, hi, log) in SEARCH_SPACE.items():
                hp[k] = trial.suggest_float(k, lo, hi, log=log)
            for k, (lo, hi) in self.complexity.items():
                hp[k] = trial.suggest_int(k, lo, hi, log=True)
            m = self._fit_one(hp, X, y, X_val, y_val)
            return log_loss(y_val, self._proba(m, X_val))

        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=self.params["n_trials"])
        self.study_ = study
        return study.best_params

    def predict_proba(self, X, groups=None):
        return self._proba(self.model_, X)


@register("lgbm")
class LightGBM(_BoostingBase):
    default = LGBM_DEFAULT
    complexity = {"num_leaves": (4, 64), "min_child_samples": (20, 500)}

    def _fit_one(self, hp, X, y, X_val, y_val):
        import lightgbm as lgb

        m = lgb.LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **hp)
        # lightgbm >= 4.7 : eval_X / eval_y ; versions antérieures : eval_set
        evals = ({"eval_X": (X_val,), "eval_y": (y_val,)} if _has_arg(m.fit, "eval_X")
                 else {"eval_set": [(X_val, y_val)]})
        m.fit(X, y, eval_metric="binary_logloss", **evals,
              callbacks=[lgb.early_stopping(self.params["early_stopping"], verbose=False)])
        return m

    @staticmethod
    def _proba(m, X):
        return m.predict_proba(X)[:, 1]

    def explain(self, X):
        contrib = self.model_.predict(X, pred_contrib=True)[:, :-1]  # dernière col = biais
        return pd.Series(np.abs(contrib).mean(axis=0), index=self.columns_).sort_values(
            ascending=False)


@register("xgb")
class XGBoost(_BoostingBase):
    default = XGB_DEFAULT
    complexity = {"max_depth": (2, 8), "min_child_weight": (1, 100)}

    def _fit_one(self, hp, X, y, X_val, y_val):
        import xgboost as xgb

        m = xgb.XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss",
                              early_stopping_rounds=self.params["early_stopping"], **hp)
        m.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return m

    @staticmethod
    def _proba(m, X):
        return m.predict_proba(X)[:, 1]

    def explain(self, X):
        import xgboost as xgb

        booster = self.model_.get_booster()
        dm = xgb.DMatrix(X, missing=np.nan)
        contrib = booster.predict(dm, pred_contribs=True,
                                  iteration_range=(0, self.model_.best_iteration + 1))[:, :-1]
        return pd.Series(np.abs(contrib).mean(axis=0), index=self.columns_).sort_values(
            ascending=False)
