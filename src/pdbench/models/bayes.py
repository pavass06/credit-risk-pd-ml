"""Régression logistique bayésienne (PyMC), reprise du notebook de Martin.

    logit(PD_i) = alpha_{groupe(i)} + x_i' beta
    alpha_g = mu + tau * z_g,   z_g ~ N(0, 1)      (paramétrisation non centrée)
    beta_j ~ N(0, 2.5²),  mu ~ N(logit(taux de défaut du train), 1.5²),  tau ~ demi-N(0, 1)

Si le dataset n'a pas de colonne de groupe, le modèle se réduit à une constante
commune. Avantage principal : un intervalle de crédibilité pour chaque PD
(axe « incertitude » du protocole) et la mise en commun partielle entre groupes.

Coût : NUTS est lent au-delà de quelques milliers de lignes. `max_train`
sous-échantillonne le train (stratifié) ; à monter si la machine le permet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pdbench.config import SEED
from pdbench.models.base import PDModel, register


@register("bayes_logit")
class BayesLogit(PDModel):
    preprocessing = "linear"
    uses_groups = True

    def __init__(self, draws: int = 1000, tune: int = 1000, chains: int = 4,
                 target_accept: float = 0.9, max_train: int = 5000, prior_sd: float = 2.5,
                 **params):
        super().__init__(draws=draws, tune=tune, chains=chains, target_accept=target_accept,
                         max_train=max_train, prior_sd=prior_sd, **params)

    def fit(self, X, y, X_val=None, y_val=None, groups=None, groups_val=None):
        import pymc as pm

        p = self.params
        y = np.asarray(y)
        idx = np.arange(len(y))
        if len(y) > p["max_train"]:
            idx, _ = train_test_split(idx, train_size=p["max_train"], stratify=y,
                                      random_state=SEED)
        Xs, ys = X.iloc[idx].to_numpy(dtype=float), y[idx]

        if groups is not None:
            self.levels_ = pd.Index(pd.unique(pd.Series(groups).astype(str)))
            g = self.levels_.get_indexer(pd.Series(groups).astype(str).iloc[idx])
        else:
            self.levels_ = pd.Index(["all"])
            g = np.zeros(len(idx), dtype=int)

        rate = np.clip(ys.mean(), 1e-3, 1 - 1e-3)
        with pm.Model() as self.pm_model_:
            mu = pm.Normal("mu", np.log(rate / (1 - rate)), 1.5)
            tau = pm.HalfNormal("tau", 1.0)
            z = pm.Normal("z", 0, 1, shape=len(self.levels_))
            alpha = pm.Deterministic("alpha", mu + tau * z)
            beta = pm.Normal("beta", 0, p["prior_sd"], shape=Xs.shape[1])
            pm.Bernoulli("y", logit_p=alpha[g] + pm.math.dot(Xs, beta), observed=ys)
            self.idata_ = pm.sample(draws=p["draws"], tune=p["tune"], chains=p["chains"],
                                    target_accept=p["target_accept"], random_seed=SEED,
                                    progressbar=False)
        post = self.idata_.posterior
        self.alpha_ = post["alpha"].stack(s=("chain", "draw")).values  # groupes x tirages
        self.mu_ = post["mu"].stack(s=("chain", "draw")).values          # tirages
        self.beta_ = post["beta"].stack(s=("chain", "draw")).values      # variables x tirages
        self.columns_ = list(X.columns)
        return self

    def _draws(self, X, groups):
        """Matrice des PD a posteriori : clients x tirages."""
        if groups is not None and len(self.levels_) > 1:
            g = self.levels_.get_indexer(pd.Series(groups).astype(str))
        else:
            g = np.zeros(len(X), dtype=int)
        a = self.alpha_[np.maximum(g, 0)]
        a[g < 0] = self.mu_  # groupe jamais vu : constante moyenne
        eta = a + X.to_numpy(dtype=float) @ self.beta_
        return 1 / (1 + np.exp(-eta))

    def predict_proba(self, X, groups=None):
        return self._draws(X, groups).mean(axis=1)

    def predict_interval(self, X, level=0.9, groups=None):
        d = self._draws(X, groups)
        q = (1 - level) / 2
        return np.quantile(d, q, axis=1), np.quantile(d, 1 - q, axis=1)

    def diagnostics(self) -> dict:
        import arviz as az

        s = az.summary(self.idata_, var_names=["mu", "tau", "beta"])
        return {"r_hat_max": float(s["r_hat"].max()), "ess_bulk_min": float(s["ess_bulk"].min()),
                "divergences": int(self.idata_.sample_stats["diverging"].sum())}

    def explain(self, X):
        return pd.Series(np.abs(self.beta_.mean(axis=1)), index=self.columns_).sort_values(
            ascending=False)
