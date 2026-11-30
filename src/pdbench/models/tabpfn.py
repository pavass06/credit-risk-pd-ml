"""TabPFN : modèle de fondation tabulaire (piste de Thomas, suggérée par EY).

Pas d'entraînement au sens classique : le modèle pré-entraîné lit le train
« en contexte ». Limites : taille du contexte (on sous-échantillonne le train
à `max_train` lignes, stratifié) et nombre de variables. Un GPU est fortement
conseillé (Colab : Exécution > Modifier le type d'exécution > GPU).

Installation : pip install -e ".[tabpfn]". Selon la version, le premier appel
télécharge les poids du modèle (connexion Internet nécessaire).
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from pdbench.config import SEED
from pdbench.models.base import PDModel, register


@register("tabpfn")
class TabPFN(PDModel):
    preprocessing = "tree"

    def __init__(self, max_train: int = 10_000, device: str = "auto", batch: int = 5000,
                 **params):
        super().__init__(max_train=max_train, device=device, batch=batch, **params)

    def fit(self, X, y, X_val=None, y_val=None, groups=None, groups_val=None):
        from tabpfn import TabPFNClassifier

        p = self.params
        y = np.asarray(y)
        idx = np.arange(len(y))
        if len(y) > p["max_train"]:
            idx, _ = train_test_split(idx, train_size=p["max_train"], stratify=y,
                                      random_state=SEED)
        extra = {k: v for k, v in p.items() if k not in {"max_train", "device", "batch"}}
        self.model_ = TabPFNClassifier(device=p["device"], random_state=SEED, **extra)
        self.model_.fit(X.iloc[idx].to_numpy(), y[idx])
        self.n_context_ = len(idx)
        return self

    def predict_proba(self, X, groups=None):
        arr, b = X.to_numpy(), self.params["batch"]
        return np.concatenate([self.model_.predict_proba(arr[i:i + b])[:, 1]
                               for i in range(0, len(arr), b)])
