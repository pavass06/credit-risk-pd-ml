"""Format commun à tous les jeux de données."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

TARGET = "target"


@dataclass
class PDDataset:
    """Un jeu de données prêt pour le benchmark.

    `df` contient les variables explicatives, la cible binaire `target`
    (1 = défaut, 0 = remboursé) et éventuellement une colonne de date.

    Seules des transformations *ligne à ligne* sont faites au chargement
    (construction de la cible, conversion de types, retrait des fuites).
    Tout ce qui s'apprend sur les données (imputation, normalisation,
    winsorisation, sélection de colonnes) se fait APRÈS le découpage,
    sur le train uniquement (voir preprocessing.py).
    """

    name: str
    df: pd.DataFrame
    segment: str  # "B2C" (particuliers) ou "B2B" (entreprises)
    date_col: str | None = None  # permet un découpage dans le temps (out-of-time)
    group_col: str | None = None  # secteur / motif : modèle hiérarchique, futurs graphes
    sensitive_cols: list[str] = field(default_factory=list)  # retirées par défaut
    description: str = ""

    def __post_init__(self) -> None:
        if TARGET not in self.df.columns:
            raise ValueError(f"{self.name} : colonne '{TARGET}' absente")
        y = self.df[TARGET]
        if y.isna().any() or not set(y.unique()) <= {0, 1}:
            raise ValueError(f"{self.name} : la cible doit être binaire 0/1 sans NaN")
        self.df[TARGET] = y.astype(int)

    def feature_cols(self, drop_sensitive: bool = True) -> list[str]:
        excluded = {TARGET}
        if self.date_col:
            excluded.add(self.date_col)  # la date sert au découpage, pas au modèle
        if drop_sensitive:
            excluded |= set(self.sensitive_cols)
        return [c for c in self.df.columns if c not in excluded]

    @property
    def default_rate(self) -> float:
        return float(self.df[TARGET].mean())

    def summary(self) -> dict:
        return {
            "dataset": self.name,
            "segment": self.segment,
            "n_rows": len(self.df),
            "n_features": len(self.feature_cols()),
            "default_rate": round(self.default_rate, 4),
            "date_col": self.date_col,
            "group_col": self.group_col,
            "sensitive_dropped": self.sensitive_cols,
        }
