import json

import numpy as np
import pytest

from pdbench import list_models, load_dataset, run
from pdbench.preprocessing import make_preprocessor, select_columns, to_model_input
from pdbench.split import make_splits


def test_temporal_split_has_no_overlap_in_time():
    ds = load_dataset("synthetic")
    s = make_splits(ds, "temporal")
    assert s.train["issue_d"].max() <= s.val["issue_d"].min()
    assert s.val["issue_d"].max() <= s.test["issue_d"].min()
    assert len(s.train) + len(s.val) + len(s.test) == len(ds.df)


def test_split_is_reproducible():
    ds = load_dataset("synthetic")
    assert make_splits(ds, "stratified").fingerprint() == make_splits(ds, "stratified").fingerprint()


def test_preprocessing_learned_on_train_only():
    ds = load_dataset("synthetic")
    s = make_splits(ds, "stratified")
    num, cat, _ = select_columns(s.train, ds.feature_cols())
    ct = make_preprocessor("linear", num, cat)
    X_tr = to_model_input(ct, s.train[num + cat], fit=True)
    X_te = to_model_input(ct, s.test[num + cat])
    assert not X_tr.isna().any().any() and not X_te.isna().any().any()
    assert X_tr["income"].mean() == pytest.approx(0, abs=1e-3)  # standardisé sur le train
    assert list(X_tr.columns) == list(X_te.columns)


def test_sensitive_and_date_columns_excluded():
    ds = load_dataset("synthetic")
    ds.sensitive_cols = ["housing"]
    feats = ds.feature_cols()
    assert "housing" not in feats and "issue_d" not in feats and "target" not in feats


def test_registry():
    assert {"logit", "logit_l2", "logit_l1", "lgbm", "xgb", "bayes_logit", "tabpfn"} <= set(
        list_models())


@pytest.mark.parametrize("model", ["logit", "logit_l2", "lgbm", "xgb"])
def test_end_to_end(model, tmp_path):
    if model in {"lgbm", "xgb"}:
        pytest.importorskip("lightgbm" if model == "lgbm" else "xgboost")
    res = run("synthetic", model, n_boot=20, results_dir=tmp_path, verbose=False)
    t = res["test"]
    assert 0.6 < t["auc"] < 1
    assert 0 < t["brier"] < 0.25
    saved = json.loads((tmp_path / "synthetic" / f"{model}.json").read_text())
    assert saved["split"]["test_fingerprint"] == res["split"]["test_fingerprint"]
    assert saved["top_features"]
    assert np.isfinite(saved["robustness"]["psi_train_test"])


def test_trees_beat_logit_on_nonlinear_data(tmp_path):
    pytest.importorskip("lightgbm")
    a = run("synthetic", "logit_l2", n_boot=0, save=False, verbose=False)["test"]["auc"]
    b = run("synthetic", "lgbm", n_boot=0, save=False, verbose=False)["test"]["auc"]
    assert b > a


@pytest.mark.slow
def test_bayes_logit_gives_intervals(tmp_path):
    pytest.importorskip("pymc")
    res = run("synthetic", "bayes_logit", params={"draws": 200, "tune": 200, "chains": 2,
                                                  "max_train": 1500},
              n_boot=0, results_dir=tmp_path, verbose=False)
    assert res["uncertainty"]["interval_width_mean"] > 0
    assert res["test"]["auc"] > 0.6
