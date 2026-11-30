"""Découpage train / validation / test, identique pour tous les modèles.

- `temporal` (par défaut si le dataset a une date) : on prédit le futur avec
  le passé. Test = les 20 % de prêts les plus récents, validation = les 20 %
  les plus récents de ce qui reste. C'est le test de robustesse du protocole.
- `stratified` : découpage aléatoire qui garde le même taux de défaut.

La validation sert à l'early stopping et au choix du seuil de décision.
Le test n'est regardé qu'une seule fois, à la fin.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from pdbench.config import SEED, TEST_SIZE, VAL_SIZE
from pdbench.data.base import TARGET, PDDataset


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    strategy: str

    def fingerprint(self) -> str:
        """Empreinte du test : deux personnes avec la même empreinte évaluent
        exactement sur les mêmes lignes."""
        idx = ",".join(map(str, sorted(self.test.index.tolist())))
        return hashlib.sha1(idx.encode()).hexdigest()[:12]

    def summary(self) -> dict:
        out = {"strategy": self.strategy, "test_fingerprint": self.fingerprint()}
        for name, part in [("train", self.train), ("val", self.val), ("test", self.test)]:
            out[f"n_{name}"] = len(part)
            out[f"default_rate_{name}"] = round(float(part[TARGET].mean()), 4)
        return out


def make_splits(ds: PDDataset, strategy: str = "auto", test_size: float = TEST_SIZE,
                val_size: float = VAL_SIZE, seed: int = SEED) -> Splits:
    if strategy == "auto":
        strategy = "temporal" if ds.date_col else "stratified"
    df = ds.df

    if strategy == "temporal":
        if not ds.date_col:
            raise ValueError(f"{ds.name} n'a pas de date : découpage temporel impossible")
        df = df.sort_values(ds.date_col, kind="mergesort")
        n_test = int(round(len(df) * test_size))
        rest, test = df.iloc[: len(df) - n_test], df.iloc[len(df) - n_test:]
        n_val = int(round(len(rest) * val_size))
        train, val = rest.iloc[: len(rest) - n_val], rest.iloc[len(rest) - n_val:]
    elif strategy == "stratified":
        rest, test = train_test_split(df, test_size=test_size, stratify=df[TARGET],
                                      random_state=seed)
        train, val = train_test_split(rest, test_size=val_size, stratify=rest[TARGET],
                                      random_state=seed)
    else:
        raise ValueError(f"Stratégie inconnue : {strategy}")

    for name, part in [("train", train), ("val", val), ("test", test)]:
        if part[TARGET].nunique() < 2:
            raise ValueError(f"L'échantillon {name} ne contient qu'une seule classe")
    return Splits(train, val, test, strategy)
