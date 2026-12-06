import numpy as np

from tutor.evaluation.calibration import reliability_table
from tutor.evaluation.metrics import compute_metrics, ece


def test_perfect_ranking():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auc"] == 1.0 and m["acc"] == 1.0
    assert m["logloss"] < 0.3 and m["brier"] < 0.05


def test_single_class_gives_nan_auc_not_crash():
    assert np.isnan(compute_metrics([1, 1, 1], [0.6, 0.7, 0.8])["auc"])


def test_ece_zero_when_calibrated_and_large_when_not():
    rng = np.random.RandomState(0)
    p = rng.rand(20000)
    y = (rng.rand(20000) < p).astype(int)
    assert ece(y, p) < 0.02
    assert ece(y, np.full(20000, 0.99)) > 0.3


def test_reliability_table_counts_add_up():
    rng = np.random.RandomState(1)
    p = rng.rand(500)
    y = (rng.rand(500) < p).astype(int)
    t = reliability_table(y, p)
    assert t["count"].sum() == 500
