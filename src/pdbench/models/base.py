"""Interface commune à tous les modèles.

Ajouter un modèle = écrire une classe qui hérite de PDModel, implémente
`fit` et `predict_proba`, et la décorer avec @register("nom"). Le reste
(découpage, prétraitement, métriques, sauvegarde) est fait par le runner.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

_REGISTRY: dict[str, Callable[..., PDModel]] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def get_model(name: str, **params) -> PDModel:
    if name not in _REGISTRY:
        raise KeyError(f"Modèle inconnu '{name}'. Disponibles : {list_models()}")
    return _REGISTRY[name](**params)


def list_models() -> list[str]:
    return list(_REGISTRY)


class PDModel:
    """Contrat :
    - `fit` reçoit des DataFrames déjà prétraités (float32) : train, et la
      validation pour l'early stopping. `groups` contient le groupe de chaque
      ligne (secteur, motif...) si le dataset en a un.
    - `predict_proba` renvoie la PD (probabilité de défaut), un vecteur 1D.
    """

    name: str = "base"
    preprocessing: str = "linear"  # "linear" ou "tree", voir preprocessing.py
    uses_groups: bool = False

    def __init__(self, **params):
        self.params = params

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame | None = None,
            y_val: np.ndarray | None = None, groups: np.ndarray | None = None,
            groups_val: np.ndarray | None = None) -> PDModel:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame, groups: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def predict_interval(self, X: pd.DataFrame, level: float = 0.9,
                         groups: np.ndarray | None = None):
        """(borne basse, borne haute) de la PD. None si le modèle ne sait pas."""
        return None

    def explain(self, X: pd.DataFrame) -> pd.Series | None:
        """Importance globale des variables (moyenne des |contributions|),
        triée par ordre décroissant. None si non disponible."""
        return None

    def get_params(self) -> dict:
        return dict(self.params)
