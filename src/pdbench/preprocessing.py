"""Prétraitement appris sur le TRAIN uniquement, puis appliqué à val et test.

Deux recettes, choisies par le modèle (attribut `preprocessing`) :

- "linear" (logit, bayésien) : médiane + winsorisation 1 %-99 % + standardisation
  pour le numérique ; mode « missing » + one-hot pour le catégoriel.
- "tree" (LightGBM, XGBoost, TabPFN) : numérique brut (les arbres gèrent les NaN),
  catégoriel en codes entiers.

Correction par rapport aux premiers notebooks : l'imputation et la winsorisation
étaient calculées sur toute la base avant le découpage, ce qui laisse fuir de
l'information du test vers le train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from pdbench.config import MAX_MISSING


class Winsorizer(BaseEstimator, TransformerMixin):
    """Écrase les valeurs extrêmes aux quantiles appris sur le train."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.names_ = (np.asarray(X.columns, dtype=object) if hasattr(X, "columns")
                       else np.asarray([f"x{i}" for i in range(np.shape(X)[1])], dtype=object))
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return self.names_ if input_features is None else np.asarray(input_features, dtype=object)


def select_columns(train: pd.DataFrame, features: list[str],
                   max_missing: float = MAX_MISSING) -> tuple[list[str], list[str], list[str]]:
    """Retire les colonnes trop vides ou constantes (mesuré sur le train) et
    sépare numérique / catégoriel. Renvoie (num, cat, colonnes retirées)."""
    dropped, num, cat = [], [], []
    for c in features:
        s = train[c]
        if s.isna().mean() > max_missing or s.nunique(dropna=True) <= 1:
            dropped.append(c)
        elif pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            cat.append(c)
        else:
            num.append(c)
    return num, cat, dropped


def make_preprocessor(kind: str, num: list[str], cat: list[str]) -> ColumnTransformer:
    if kind == "linear":
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("winsor", Winsorizer()),
            ("scale", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                     drop="if_binary", sparse_output=False)),
        ])
    elif kind == "tree":
        num_pipe = "passthrough"
        cat_pipe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                  encoded_missing_value=-1)
    else:
        raise ValueError(f"Prétraitement inconnu : {kind}")

    transformers = []
    if num:
        transformers.append(("num", num_pipe, num))
    if cat:
        transformers.append(("cat", cat_pipe, cat))
    ct = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def to_model_input(ct: ColumnTransformer, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    """Applique le prétraitement et renvoie un DataFrame de float32 avec des noms
    de colonnes propres (utile pour l'explicabilité)."""
    if fit:
        ct.fit(_as_object(df))
    out = ct.transform(_as_object(df)).astype("float32")
    out.columns = [str(c).replace(" ", "_") for c in out.columns]
    return out


def _as_object(df: pd.DataFrame) -> pd.DataFrame:
    """Les encodeurs sklearn préfèrent des colonnes catégorielles en object."""
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df
