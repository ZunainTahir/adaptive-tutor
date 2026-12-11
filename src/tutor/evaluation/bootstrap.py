"""Student-level bootstrap: resample whole students (not rows), because rows of one student are not independent."""
import numpy as np
from sklearn.metrics import roc_auc_score


def _groups(user_ids):
    order = np.argsort(user_ids, kind="stable")
    u = np.asarray(user_ids)[order]
    cut = np.r_[0, np.flatnonzero(np.diff(u)) + 1, len(u)]
    return order, [order[cut[i]:cut[i + 1]] for i in range(len(cut) - 1)]


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def bootstrap_auc(y, p, user_ids, n_boot=300, seed=0, alpha=0.05):
    """Returns (auc, lo, hi)."""
    y, p = np.asarray(y), np.asarray(p, float)
    _, groups = _groups(user_ids)
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        vals.append(_auc(y[idx], p[idx]))
    vals = np.array(vals)
    return float(_auc(y, p)), float(np.nanquantile(vals, alpha / 2)), float(np.nanquantile(vals, 1 - alpha / 2))


def paired_auc_diff(y, p_a, p_b, user_ids, n_boot=300, seed=0, alpha=0.05):
    """AUC(a) - AUC(b) on the same rows, with a student-level bootstrap interval. Returns (diff, lo, hi)."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a, float), np.asarray(p_b, float)
    _, groups = _groups(user_ids)
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        vals.append(_auc(y[idx], p_a[idx]) - _auc(y[idx], p_b[idx]))
    vals = np.array(vals)
    return float(_auc(y, p_a) - _auc(y, p_b)), float(np.nanquantile(vals, alpha / 2)), \
        float(np.nanquantile(vals, 1 - alpha / 2))
