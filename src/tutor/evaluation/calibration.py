import numpy as np
import pandas as pd


def reliability_table(y, p, n_bins=10) -> pd.DataFrame:
    """Per-bin mean prediction vs observed rate. A calibrated model lies on the diagonal."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": b, "mean_pred": p[m].mean(), "frac_pos": y[m].mean(), "count": int(m.sum())})
    return pd.DataFrame(rows)
