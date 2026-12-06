"""Student-level cross-validation. The holdout students are never used here (final evaluation only)."""
from datetime import datetime

import numpy as np
import pandas as pd

from tutor.data.splits import iter_folds, tail_mask
from tutor.evaluation.metrics import compute_metrics


def cross_validate(make_model, df: pd.DataFrame, tail_fraction: float = 0.2):
    """df needs a `fold` column and a default RangeIndex. Returns (per-fold metrics, out-of-fold predictions)."""
    tail = tail_mask(df, tail_fraction)
    oof = pd.Series(np.nan, index=df.index)
    rows = []
    for k, tr, va in iter_folds(df):
        model = make_model()
        model.fit(df.loc[tr])
        p = np.asarray(model.predict(df.loc[va]), dtype=float)
        oof.loc[va] = p
        y = df.loc[va, "correct"].to_numpy()
        t = tail.loc[va].to_numpy()
        m, mt = compute_metrics(y, p), compute_metrics(y[t], p[t])
        rows.append({"fold": k, **m, "auc_tail": mt["auc"], "logloss_tail": mt["logloss"], "n_val": len(va)})
    return pd.DataFrame(rows), oof


def summarise(name: str, cv: pd.DataFrame, phase: str, dataset: str = "assistments2009", notes: str = "") -> dict:
    """One row for results_table.csv."""
    return {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "phase": phase,
        "model": name,
        "dataset": dataset,
        "protocol": f"{len(cv)}fold_student_cv",
        "auc_mean": cv["auc"].mean(), "auc_std": cv["auc"].std(ddof=1),
        "logloss_mean": cv["logloss"].mean(), "brier_mean": cv["brier"].mean(),
        "acc_mean": cv["acc"].mean(), "ece_mean": cv["ece"].mean(),
        "auc_tail_mean": cv["auc_tail"].mean(),
        "notes": notes,
    }
