"""Registre des jeux de données : `load_dataset("german")`."""

from __future__ import annotations

from collections.abc import Callable

from pdbench.data.base import TARGET, PDDataset
from pdbench.data.loaders import (
    DataNotFoundError,
    load_german,
    load_hmeq,
    load_home_credit,
    load_lending_club,
    load_sba,
    load_synthetic,
    load_taiwan,
)

DATASETS: dict[str, Callable[..., PDDataset]] = {
    "synthetic": load_synthetic,
    "german": load_german,
    "lending_club": load_lending_club,
    "home_credit": load_home_credit,
    "sba": load_sba,
    "taiwan": load_taiwan,
    "hmeq": load_hmeq,
}


def list_datasets() -> list[str]:
    return list(DATASETS)


def load_dataset(name: str, **kwargs) -> PDDataset:
    if name not in DATASETS:
        raise KeyError(f"Dataset inconnu '{name}'. Disponibles : {list_datasets()}")
    return DATASETS[name](**kwargs)


__all__ = ["PDDataset", "TARGET", "DATASETS", "DataNotFoundError", "load_dataset",
           "list_datasets"]
