"""Registre des modèles. Importer un module suffit à enregistrer ses modèles.

Les dépendances lourdes (lightgbm, xgboost, pymc, tabpfn) ne sont importées
qu'au moment du `fit` : on peut lancer la logit sans les avoir installées.
"""

from pdbench.models import bayes, logit, tabpfn, trees  # noqa: F401  (enregistrement)
from pdbench.models.base import PDModel, get_model, list_models, register

__all__ = ["PDModel", "get_model", "list_models", "register"]
