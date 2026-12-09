import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def permutation_importance(model, val_df, n_repeats=3, seed=42, max_rows=30000):
    """AUC drop when one feature column is shuffled (model is a fitted FeatureModel).

    Correlated features share credit, so read groups of features together.
    The model input is built on the full frame first (some features need whole histories), then rows are sampled.
    """
    rng = np.random.RandomState(seed)
    X, y = model.matrix(val_df), val_df["correct"].to_numpy()
    if len(y) > max_rows:
        keep = rng.choice(len(y), max_rows, replace=False)
        X, y = X[keep], y[keep]
    base = roc_auc_score(y, model.predict_matrix(X))
    rows = []
    for j, name in enumerate(model.names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y, model.predict_matrix(Xp)))
        rows.append({"feature": name, "auc_drop_mean": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return base, pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)
