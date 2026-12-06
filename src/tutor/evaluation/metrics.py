import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def compute_metrics(y, p):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "logloss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "acc": accuracy_score(y, (p >= 0.5).astype(int)),
        "ece": ece(y, p),
    }
