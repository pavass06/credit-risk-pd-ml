"""Téléchargement automatique des jeux de données depuis leur source officielle.

Au premier `load_dataset("taiwan")`, si les fichiers ne sont pas déjà dans
`DATA_DIR/<nom>/`, ils sont téléchargés puis gardés en cache. Rien ne passe
par le Drive et rien n'est versionné dans le repo (licences des données).

    pdbench download -d all        # tout récupérer d'avance
    pdbench download -d german taiwan

Sources :
- UCI (sans compte) : German Credit, Taiwan Bankruptcy (CC BY 4.0).
- Kaggle via `kagglehub` : Lending Club, SBA, HMEQ (jeux publics) et Home Credit
  (compétition : compte Kaggle + règlement accepté une fois sur le site).

Pour Kaggle, si un compte est demandé : créer un jeton sur
https://www.kaggle.com/settings (section API), puis au choix
`export KAGGLE_API_TOKEN=...`, ou `KAGGLE_USERNAME` + `KAGGLE_KEY`,
ou le fichier `~/.kaggle/kaggle.json`. Jamais dans le repo.

Désactiver le téléchargement automatique : `export PDBENCH_AUTO_DOWNLOAD=0`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from pdbench.config import DATA_DIR

GERMAN_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "statlog/german/german.data")
TAIWAN_URL = ("https://archive.ics.uci.edu/static/public/572/"
              "taiwanese+bankruptcy+prediction.zip")

# nom -> comment l'obtenir. `files` = le fichier que le chargeur lira.
SOURCES: dict[str, dict] = {
    "german": {"kind": "url", "url": GERMAN_URL, "files": ["german.data"],
               "page": "https://archive.ics.uci.edu/dataset/144"},
    "taiwan": {"kind": "zip", "url": TAIWAN_URL, "files": ["data.csv"],
               "page": "https://archive.ics.uci.edu/dataset/572"},
    "lending_club": {"kind": "kaggle_dataset", "handle": "ethon0426/lending-club-20072020q1",
                     "files": ["Loan_status_2007-2020Q3.gzip"],
                     "page": "https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1"},
    "sba": {"kind": "kaggle_dataset",
            "handle": "mirbektoktogaraev/should-this-loan-be-approved-or-denied",
            "files": ["SBAnational.csv"],
            "page": "https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied"},
    "hmeq": {"kind": "kaggle_dataset", "handle": "ajay1735/hmeq-data", "files": ["hmeq.csv"],
             "page": "https://www.kaggle.com/datasets/ajay1735/hmeq-data"},
    "home_credit": {"kind": "kaggle_competition", "handle": "home-credit-default-risk",
                    "files": ["application_train.csv"],
                    "page": "https://www.kaggle.com/competitions/home-credit-default-risk/rules"},
}


class DownloadError(RuntimeError):
    pass


def auto_download_enabled() -> bool:
    return os.environ.get("PDBENCH_AUTO_DOWNLOAD", "1").lower() not in {"0", "false", "no"}


def fetch(name: str, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Télécharge le jeu `name` dans `data_dir/name/` et renvoie ce dossier."""
    if name not in SOURCES:
        raise KeyError(f"Pas de source de téléchargement pour '{name}'")
    src = SOURCES[name]
    folder = Path(data_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    if not force and all(_exists(folder, f) for f in src["files"]):
        return folder

    kind = src["kind"]
    print(f"[pdbench] téléchargement de {name} depuis {src['page']} ...")
    if kind == "url":
        _download_url(src["url"], folder / src["files"][0])
    elif kind == "zip":
        _download_zip(src["url"], folder)
    elif kind in {"kaggle_dataset", "kaggle_competition"}:
        _download_kaggle(name, src, folder, force)
    else:  # pragma: no cover
        raise ValueError(kind)

    missing = [f for f in src["files"] if not _exists(folder, f)]
    if missing:
        raise DownloadError(f"{name} : téléchargé mais {missing} introuvable(s) dans {folder}")
    print(f"[pdbench] {name} prêt dans {folder}")
    return folder


def _exists(folder: Path, filename: str) -> bool:
    return any(folder.rglob(filename))


def _download_url(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"Téléchargement impossible : {url} ({e})") from e


def _download_zip(url: str, folder: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "archive.zip"
        _download_url(url, archive)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (folder / member.filename).resolve()
                if not str(target).startswith(str(folder.resolve())):
                    raise DownloadError(f"Chemin suspect dans l'archive : {member.filename}")
            z.extractall(folder)


def _download_kaggle(name: str, src: dict, folder: Path, force: bool) -> None:
    try:
        import kagglehub
    except ImportError as e:  # pragma: no cover
        raise DownloadError("Installer kagglehub : pip install kagglehub") from e

    download = (kagglehub.competition_download if src["kind"] == "kaggle_competition"
                else kagglehub.dataset_download)
    try:
        for f in src["files"]:
            path = Path(download(src["handle"], path=f, force_download=force,
                                 output_dir=str(folder)))
            if path.is_file() and path.parent != folder:
                shutil.copy2(path, folder / path.name)
            elif path.is_dir():
                for p in path.rglob(f):
                    shutil.copy2(p, folder / p.name)
    except Exception as e:
        hint = (f"Accepter une fois le règlement de la compétition : {src['page']}\n"
                if src["kind"] == "kaggle_competition" else "")
        raise DownloadError(
            f"{name} : échec du téléchargement Kaggle ({type(e).__name__}: {e}).\n{hint}"
            "Si un compte est demandé : jeton sur https://www.kaggle.com/settings (section API), "
            "puis `export KAGGLE_API_TOKEN=...` (ou ~/.kaggle/kaggle.json). "
            "Sinon, télécharger à la main depuis " + src["page"] + f" vers {folder}"
        ) from e
