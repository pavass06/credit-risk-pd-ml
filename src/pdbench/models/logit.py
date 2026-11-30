"""Régression logistique : le modèle de référence (baseline EY).

- `logit`    : maximum de vraisemblance, sans pénalisation (« manuel bancaire »)
- `logit_l2` : Ridge, force de pénalisation choisie par validation croisée
- `logit_l1` : Lasso (sélection de variables), idem
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from pdbench.config import SEED
from pdbench.models.base import PDModel, register


class _LogitBase(PDModel):
    preprocessing = "linear"
    penalty: str | None = None

    def __init__(self, Cs: int = 10, cv: int = 5, max_iter: int = 3000, **params):
        super().__init__(Cs=Cs, cv=cv, max_iter=max_iter, **params)

    def fit(self, X, y, X_val=None, y_val=None, groups=None, groups_val=None):
        p = self.params
        if self.penalty is None:
            self.model_ = LogisticRegression(C=np.inf, max_iter=p["max_iter"])
        else:
            solver = "saga" if self.penalty == "l1" else "lbfgs"
            self.model_ = LogisticRegressionCV(
                Cs=p["Cs"], cv=p["cv"], l1_ratios=(1.0 if self.penalty == "l1" else 0.0,),
                solver=solver, scoring="neg_log_loss", max_iter=p["max_iter"],
                random_state=SEED, n_jobs=-1, use_legacy_attributes=False,
            ) if _new_sklearn() else LogisticRegressionCV(
                Cs=p["Cs"], cv=p["cv"], penalty=self.penalty, solver=solver,
                scoring="neg_log_loss", max_iter=p["max_iter"], random_state=SEED, n_jobs=-1,
            )
        self.model_.fit(X, y)
        self.columns_ = list(X.columns)
        return self

    def predict_proba(self, X, groups=None):
        return self.model_.predict_proba(X)[:, 1]

    def coefficients(self) -> pd.Series:
        return pd.Series(self.model_.coef_.ravel(), index=self.columns_)

    def explain(self, X):
        # Variables standardisées : |coef| est comparable d'une variable à l'autre.
        c = self.coefficients()
        return c.abs().sort_values(ascending=False)


def _new_sklearn() -> bool:
    """sklearn >= 1.8 remplace `penalty` par `l1_ratios` dans LogisticRegressionCV."""
    import inspect
    return "use_legacy_attributes" in inspect.signature(LogisticRegressionCV).parameters


@register("logit")
class Logit(_LogitBase):
    penalty = None


@register("logit_l2")
class LogitRidge(_LogitBase):
    penalty = "l2"


@register("logit_l1")
class LogitLasso(_LogitBase):
    penalty = "l1"
