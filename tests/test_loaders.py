"""Les chargeurs sont testés sur de petits fichiers factices au format réel
(les vraies données ne sont pas dans le dépôt)."""

import numpy as np
import pandas as pd
import pytest

from pdbench.data.loaders import load_lending_club, load_sba

N = 400
rng = np.random.default_rng(0)


def _fake_lending_club(folder, compression="gzip"):
    months = pd.date_range("2016-01-01", "2020-06-01", freq="MS").strftime("%b-%Y")
    df = pd.DataFrame({
        "id": range(N), "loan_amnt": rng.integers(1000, 35000, N), "funded_amnt": 1,
        "term": rng.choice([" 36 months", " 60 months"], N),
        "int_rate": [f"{x:.2f}%" for x in rng.uniform(5, 25, N)], "grade": "A",
        "emp_length": rng.choice(["< 1 year", "3 years", "10+ years", None], N),
        "issue_d": rng.choice(months, N), "purpose": rng.choice(["car", "other"], N),
        "loan_status": rng.choice(["Fully Paid", "Charged Off", "Current"], N),
        "dti": rng.uniform(-1, 40, N), "addr_state": "CA", "total_pymnt": 1.0,
        "earliest_cr_line": "Jan-2001", "fico_range_low": 700, "fico_range_high": 704,
    })
    folder.mkdir(parents=True)
    # Le fichier Kaggle s'appelle .gzip mais est un CSV en clair : on teste les deux cas.
    df.to_csv(folder / "Loan_status_2007-2020Q3.gzip", index=False, compression=compression)


@pytest.mark.parametrize("compression", ["gzip", None])
def test_lending_club_loader(tmp_path, compression):
    _fake_lending_club(tmp_path / "lending_club", compression)
    ds = load_lending_club(tmp_path)
    feats = ds.feature_cols()
    assert set(ds.df["target"].unique()) <= {0, 1}
    assert pd.api.types.is_numeric_dtype(ds.df["int_rate"])  # "13.5%" -> 13.5
    assert ds.df["term"].isin([36, 60]).all()
    assert ds.df["emp_length"].dropna().isin([0, 3, 10]).all()
    assert (ds.df["dti"].dropna() >= 0).all()
    for leak in ["grade", "funded_amnt", "total_pymnt"]:  # fuites retirées
        assert leak not in ds.df
    assert "addr_state" not in feats and "issue_d" not in feats
    assert {"credit_history_years", "fico_avg"} <= set(feats)


def test_sba_loader(tmp_path):
    folder = tmp_path / "sba"
    folder.mkdir()
    dates = pd.Series(pd.to_datetime(["1995-03-01", "2005-07-15", "2010-01-20"] * (N // 3 + 1)))
    pd.DataFrame({
        "LoanNr_ChkDgt": range(N), "Name": "x", "City": "y", "Zip": 1,
        "State": rng.choice(["CA", "TX"], N), "BankState": rng.choice(["CA", "TX"], N),
        "Bank": "B", "NAICS": rng.choice([0, 451120, 722410], N),
        "ApprovalDate": dates[:N].dt.strftime("%d-%b-%y"), "ApprovalFY": "2000",
        "Term": 84, "NoEmp": 3, "NewExist": 1.0, "CreateJob": 0, "RetainedJob": 1,
        "FranchiseCode": rng.choice([0, 1, 12345], N), "UrbanRural": 1,
        "RevLineCr": rng.choice(["Y", "N", "T"], N), "LowDoc": rng.choice(["Y", "N", "C"], N),
        "ChgOffDate": None, "DisbursementDate": "x", "DisbursementGross": "$60,000.00 ",
        "BalanceGross": "$0.00 ", "ChgOffPrinGr": "$0.00 ",
        "MIS_Status": rng.choice(["P I F", "CHGOFF", None], N),
        "GrAppv": "$100,000.00 ", "SBA_Appv": "$50,000.00 ",
    }).to_csv(folder / "SBAnational.csv", index=False)
    ds = load_sba(tmp_path)
    assert ds.df["ApprovalDate"].dt.year.between(1987, 2014).all()  # siècle corrigé
    assert ds.df["sba_share"].eq(0.5).all()                           # montants "$" parsés
    assert "ChgOffPrinGr" not in ds.df and "Name" not in ds.df       # fuite + identité retirées
    assert set(ds.df["RevLineCr"].dropna().unique()) <= {"Y", "N"}
    assert ds.segment == "B2B" and ds.group_col == "sector"
