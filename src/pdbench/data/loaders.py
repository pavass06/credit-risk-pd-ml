"""Chargeurs des jeux de données retenus par l'équipe (cf. Meeting_2 / Meeting_3).

Chaque chargeur lit les fichiers bruts dans `DATA_DIR/<nom>/` et renvoie un
PDDataset. S'ils n'y sont pas, ils sont téléchargés automatiquement depuis leur
source officielle (voir download.py). Les données ne sont JAMAIS versionnées.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pdbench.config import DATA_DIR, SEED
from pdbench.data.base import TARGET, PDDataset
from pdbench.data.download import SOURCES, DownloadError, auto_download_enabled, fetch


class DataNotFoundError(FileNotFoundError):
    pass


def _search(folder: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        if (folder / name).exists():
            return folder / name
    if folder.exists():  # fichiers rangés dans un sous-dossier (archive dézippée)
        for name in candidates:
            hit = next(folder.rglob(name), None)
            if hit is not None:
                return hit
    return None


def _find(folder: Path, candidates: list[str], how_to: str) -> Path:
    """Cherche le fichier ; à défaut, le télécharge depuis sa source (dossier = nom
    du dataset). Lève DataNotFoundError avec la marche à suivre si rien ne marche."""
    hit = _search(folder, candidates)
    if hit is not None:
        return hit
    name = folder.name
    error = ""
    if name in SOURCES and auto_download_enabled():
        try:
            fetch(name, folder.parent)
            hit = _search(folder, candidates)
            if hit is not None:
                return hit
        except DownloadError as e:
            error = f"\n{e}"
    raise DataNotFoundError(
        f"Aucun de {candidates} trouvé dans {folder}.{error}\n{how_to}\n"
        "Voir data/README.md, ou lancer `pdbench download -d " + name + "`."
    )


def _read_any(path: Path, **kw) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    # On regarde le contenu, pas l'extension : le fichier Kaggle de Lending Club
    # s'appelle « .gzip » mais c'est un CSV en clair.
    with open(path, "rb") as f:
        is_gzip = f.read(2) == b"\x1f\x8b"
    compression = "gzip" if is_gzip else ("infer" if path.suffix not in {".gz", ".gzip"} else None)
    return pd.read_csv(path, low_memory=False, compression=compression, **kw)


def _is_text(s: pd.Series) -> bool:
    """Vrai pour les colonnes texte (object en pandas 2, str en pandas 3)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _text_to_category(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if _is_text(df[c]):
            df[c] = df[c].astype("category")
    return df


def _to_number(s: pd.Series) -> pd.Series:
    """'$60,000.00 ' -> 60000.0 ; '13.5%' -> 13.5."""
    if not _is_text(s):
        return s
    cleaned = s.astype(str).str.replace(r"[$,%\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


# ---------------------------------------------------------------------------
# Synthétique : pour les tests, la CI et la démo (aucun téléchargement)
# ---------------------------------------------------------------------------
def load_synthetic(n: int = 6000, seed: int = SEED) -> PDDataset:
    """Données simulées avec un effet non linéaire (pour que les arbres aient
    quelque chose à capter), des catégories, des NaN et une date."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.5, 0.5, n)
    dti = rng.uniform(0, 45, n)
    age = rng.integers(19, 75, n).astype(float)
    rate = rng.uniform(5, 25, n)
    sector = rng.choice(["retail", "industry", "services", "construction"], n,
                        p=[0.4, 0.2, 0.3, 0.1])
    housing = rng.choice(["own", "rent", "mortgage"], n)
    sector_effect = pd.Series(sector).map(
        {"retail": 0.0, "industry": -0.3, "services": -0.1, "construction": 0.7}).to_numpy()
    logit = (-4.3 + 0.09 * rate + 0.03 * dti - 0.4 * np.log(income / 36000)
             + 1.0 * ((age < 25) | (age > 65)) + 2.0 * (dti > 30) * (rate > 17)
             + sector_effect)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 365 * 6, n), unit="D")
    df = pd.DataFrame({"income": income, "dti": dti, "age": age, "int_rate": rate,
                       "sector": sector, "housing": housing, "issue_d": dates, TARGET: y})
    df.loc[rng.random(n) < 0.05, "dti"] = np.nan
    df.loc[rng.random(n) < 0.03, "housing"] = np.nan
    return PDDataset("synthetic", df, segment="B2C", date_col="issue_d",
                     group_col="sector", description="Données simulées (tests / démo).")


# ---------------------------------------------------------------------------
# German Credit (UCI Statlog) — B2C, 1 000 prêts, ~30 % de défaut, pas de date
# ---------------------------------------------------------------------------
GERMAN_COLS = [
    "compte_courant", "duree_mois", "historique_credit", "motif", "montant",
    "epargne", "anciennete_emploi", "taux_effort", "statut_perso_sexe",
    "autres_debiteurs", "anciennete_residence", "patrimoine", "age",
    "autres_credits", "logement", "nb_credits", "emploi", "nb_personnes_charge",
    "telephone", "travailleur_etranger", "classe",
]
GERMAN_MOTIFS = {
    "A40": "voiture_neuve", "A41": "voiture_occasion", "A42": "mobilier",
    "A43": "radio_tv", "A44": "electromenager", "A45": "reparations",
    "A46": "etudes", "A48": "reconversion", "A49": "professionnel", "A410": "autres",
}


def load_german(data_dir: Path = DATA_DIR) -> PDDataset:
    folder = data_dir / "german"
    path = _find(folder, ["german.data"], "UCI : https://archive.ics.uci.edu/dataset/144")
    df = pd.read_csv(path, sep=" ", header=None, names=GERMAN_COLS)
    df[TARGET] = (df.pop("classe") == 2).astype(int)
    df["motif"] = df["motif"].map(GERMAN_MOTIFS)
    df["montant_log"] = np.log(df.pop("montant"))
    df = _text_to_category(df)
    return PDDataset(
        "german", df, segment="B2C", group_col="motif",
        sensitive_cols=["statut_perso_sexe", "travailleur_etranger"],
        description="UCI Statlog German Credit, 1994, crédit conso, sans date.",
    )


# ---------------------------------------------------------------------------
# Lending Club 2007-2020Q3 — B2C, dataset de travail
# ---------------------------------------------------------------------------
LC_USELESS = ["Unnamed: 0", "id", "member_id", "url", "desc", "title", "emp_title",
              "zip_code", "policy_code", "pymnt_plan"]
# Connues seulement APRÈS l'octroi (fuite d'information). grade/sub_grade sont
# retirées car int_rate en est la traduction directe (choix de l'équipe, à rediscuter).
LC_LEAKAGE = [
    "funded_amnt", "funded_amnt_inv", "grade", "sub_grade", "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "debt_settlement_flag", "hardship_flag", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term",
    "debt_settlement_flag_date", "hardship_type", "hardship_reason", "hardship_status",
    "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status", "hardship_amount",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "orig_projected_additional_accrued_interest", "deferral_term", "initial_list_status",
]


def load_lending_club(data_dir: Path = DATA_DIR, min_year: int | None = None) -> PDDataset:
    folder = data_dir / "lending_club"
    path = _find(
        folder,
        ["Loan_status_2007-2020Q3.gzip", "Loan_status_2007-2020Q3.csv",
         "lending_club.parquet", "data_projet.xlsx"],
        "Kaggle : ethon0426/lending-club-20072020q1",
    )
    df = _read_any(path)
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df[TARGET] = (df.pop("loan_status") == "Charged Off").astype(int)
    df = df.drop(columns=[c for c in LC_USELESS + LC_LEAKAGE if c in df.columns])

    if "term" in df:
        df["term"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    for c in ["int_rate", "revol_util"]:
        if c in df:
            df[c] = _to_number(df[c])
    if "emp_length" in df:
        s = df["emp_length"].astype(str).replace({"< 1 year": "0", "10+ years": "10"})
        df["emp_length"] = pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce")
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    if "earliest_cr_line" in df:
        ecl = pd.to_datetime(df.pop("earliest_cr_line"), format="%b-%Y", errors="coerce")
        df["credit_history_years"] = (df["issue_d"] - ecl).dt.days / 365.25
    if {"fico_range_low", "fico_range_high"} <= set(df.columns):
        df["fico_avg"] = (df.pop("fico_range_low") + df.pop("fico_range_high")) / 2
    if "dti" in df:
        df.loc[df["dti"] < 0, "dti"] = np.nan
    df = df.dropna(subset=["issue_d"])
    if min_year:
        df = df[df["issue_d"].dt.year >= min_year]
    df = _text_to_category(df)
    return PDDataset(
        "lending_club", df.reset_index(drop=True), segment="B2C", date_col="issue_d",
        group_col="purpose", sensitive_cols=["addr_state"],
        description="Lending Club 2007-2020Q3, prêts terminés (Fully Paid / Charged Off).",
    )


# ---------------------------------------------------------------------------
# Home Credit Default Risk — B2C, table application_train uniquement (v1)
# ---------------------------------------------------------------------------
def load_home_credit(data_dir: Path = DATA_DIR) -> PDDataset:
    folder = data_dir / "home_credit"
    path = _find(folder, ["application_train.csv", "application_train.parquet"],
                 "Kaggle : competitions/home-credit-default-risk")
    df = _read_any(path)
    df = df.rename(columns={"TARGET": TARGET}).drop(columns=["SK_ID_CURR"])
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)  # valeur sentinelle
    df = _text_to_category(df)
    return PDDataset(
        "home_credit", df, segment="B2C", group_col="ORGANIZATION_TYPE",
        sensitive_cols=["CODE_GENDER", "NAME_FAMILY_STATUS"],
        description="Home Credit (Kaggle), application_train seule, sans date.",
    )


# ---------------------------------------------------------------------------
# SBA National — B2B (PME, USA, 1987-2014)
# ---------------------------------------------------------------------------
def load_sba(data_dir: Path = DATA_DIR) -> PDDataset:
    folder = data_dir / "sba"
    path = _find(folder, ["SBAnational.csv", "sba.parquet"],
                 "Kaggle : mirbektoktogaraev/should-this-loan-be-approved-or-denied")
    df = _read_any(path)
    df = df[df["MIS_Status"].isin(["P I F", "CHGOFF"])].copy()
    df[TARGET] = (df.pop("MIS_Status") == "CHGOFF").astype(int)
    # Identifiants, adresse (sensible) et variables connues après le défaut
    df = df.drop(columns=[c for c in ["LoanNr_ChkDgt", "Name", "City", "Zip", "ChgOffDate",
                                      "ChgOffPrinGr", "BalanceGross", "DisbursementDate",
                                      "ApprovalFY"] if c in df.columns])
    for c in ["DisbursementGross", "GrAppv", "SBA_Appv"]:
        df[c] = _to_number(df[c])
    df["ApprovalDate"] = pd.to_datetime(df["ApprovalDate"], format="%d-%b-%y", errors="coerce")
    # %y met 1969-1999 en 2069-2099 : on corrige
    future = df["ApprovalDate"].dt.year > 2014
    df.loc[future, "ApprovalDate"] -= pd.DateOffset(years=100)
    df["sector"] = df.pop("NAICS").astype(str).str[:2].replace({"0": "unknown"})
    df["is_franchise"] = (pd.to_numeric(df.pop("FranchiseCode"), errors="coerce") > 1).astype(int)
    df["sba_share"] = df["SBA_Appv"] / df["GrAppv"]
    df["same_state_bank"] = (df["State"] == df["BankState"]).astype(int)
    for c in ["RevLineCr", "LowDoc"]:
        df[c] = df[c].where(df[c].isin(["Y", "N"]))
    df = df.dropna(subset=["ApprovalDate"])
    df = _text_to_category(df)
    return PDDataset(
        "sba", df.reset_index(drop=True), segment="B2B", date_col="ApprovalDate",
        group_col="sector", description="SBA National (prêts PME USA, 1987-2014).",
    )


# ---------------------------------------------------------------------------
# Taiwanese Company Bankruptcy — B2B, 6 819 entreprises cotées, ratios financiers
# ---------------------------------------------------------------------------
def load_taiwan(data_dir: Path = DATA_DIR) -> PDDataset:
    folder = data_dir / "taiwan"
    path = _find(folder, ["data.csv", "taiwan_bankruptcy.csv"],
                 "Kaggle : fedesoriano/company-bankruptcy-prediction")
    df = _read_any(path)
    df.columns = [c.strip() for c in df.columns]
    df[TARGET] = df.pop("Bankrupt?").astype(int)
    return PDDataset("taiwan", df, segment="B2B",
                     description="Taiwan Economic Journal 1999-2009, 95 ratios, sans date.")


# ---------------------------------------------------------------------------
# HMEQ — B2C, prêts sur valeur domiciliaire (5 960 lignes)
# ---------------------------------------------------------------------------
def load_hmeq(data_dir: Path = DATA_DIR) -> PDDataset:
    folder = data_dir / "hmeq"
    path = _find(folder, ["hmeq.csv"], "Kaggle : ajay1735/hmeq-data")
    df = _read_any(path)
    df[TARGET] = df.pop("BAD").astype(int)
    for c in ["REASON", "JOB"]:
        df[c] = df[c].astype("category")
    return PDDataset("hmeq", df, segment="B2C", group_col="JOB",
                     description="HMEQ, crédit hypothécaire, sans date.")
