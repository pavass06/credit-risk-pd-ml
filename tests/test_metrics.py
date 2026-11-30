import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_curve

from pdbench import metrics as M


@pytest.fixture
def yp():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 3000)
    p = np.clip(0.2 + 0.25 * (y - 0.2) + rng.normal(0, 0.15, 3000), 0.001, 0.999)
    return y, p


def test_ks_matches_roc(yp):
    y, p = yp
    fpr, tpr, _ = roc_curve(y, p)
    assert M.ks_statistic(y, p) == pytest.approx(np.max(tpr - fpr), abs=1e-9)


def test_gini_is_2auc_minus_1(yp):
    d = M.discrimination(*yp)
    assert d["gini"] == pytest.approx(2 * d["auc"] - 1)


def test_threshold_metrics_match_sklearn(yp):
    y, p = yp
    thr = 0.3
    out = M.threshold_metrics(y, p, thr)
    pred = (p >= thr).astype(int)
    assert out["precision"] == pytest.approx(precision_score(y, pred))
    assert out["recall"] == pytest.approx(recall_score(y, pred))
    assert out["f1"] == pytest.approx(f1_score(y, pred))


def test_best_threshold_is_optimal(yp):
    y, p = yp
    thr = M.best_threshold(y, p, "f2")
    best = M.threshold_metrics(y, p, thr)["f2"]
    for t in np.linspace(0.05, 0.95, 37):
        assert M.threshold_metrics(y, p, t)["f2"] <= best + 1e-12


def test_cost_threshold_minimises_cost(yp):
    y, p = yp
    thr = M.best_threshold(y, p, "cost", cost_fn=10, cost_fp=1)
    best = M.threshold_metrics(y, p, thr, 10, 1)["cost"]
    for t in np.linspace(0.05, 0.95, 37):
        assert M.threshold_metrics(y, p, t, 10, 1)["cost"] >= best - 1e-12


def test_calibration_perfect_model():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.6, 50_000)
    y = rng.binomial(1, p)
    c = M.calibration(y, p)
    assert c["ece"] < 0.01
    assert c["calib_slope"] == pytest.approx(1, abs=0.05)
    assert c["calib_intercept"] == pytest.approx(0, abs=0.05)


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(2)
    a = rng.uniform(size=10_000)
    assert M.psi(a, a) == pytest.approx(0, abs=1e-9)
    assert M.psi(a, a ** 3) > 0.25


def test_bootstrap_ci_contains_point(yp):
    y, p = yp
    ci = M.bootstrap_ci(y, p, n_boot=100)
    auc = M.discrimination(y, p)["auc"]
    assert ci["auc_ci"][0] <= auc <= ci["auc_ci"][1]
