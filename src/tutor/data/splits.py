"""Student-level splits. No student may appear in more than one of: holdout, fold 0..k-1."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HOLDOUT = -1


def assign_student_splits(df: pd.DataFrame, n_folds: int = 5, holdout_fraction: float = 0.15,
                          seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame(user_id, fold). fold == -1 means unseen holdout student."""
    users = np.array(sorted(df["user_id"].unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(users)

    n_hold = int(round(len(users) * holdout_fraction))
    holdout, rest = users[:n_hold], users[n_hold:]

    rows = [(u, HOLDOUT) for u in holdout]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(kf.split(rest)):
        rows.extend((u, k) for u in rest[val_idx])

    return pd.DataFrame(rows, columns=["user_id", "fold"]).sort_values("user_id").reset_index(drop=True)


def attach_folds(df: pd.DataFrame, assignment: pd.DataFrame) -> pd.DataFrame:
    return df.merge(assignment, on="user_id", how="left", validate="many_to_one")


def iter_folds(df_with_folds: pd.DataFrame):
    """Yield (fold, train_index, val_index). Holdout students are never in train or val."""
    folds = sorted(f for f in df_with_folds["fold"].unique() if f != HOLDOUT)
    for k in folds:
        train = df_with_folds.index[(df_with_folds["fold"] != k) & (df_with_folds["fold"] != HOLDOUT)]
        val = df_with_folds.index[df_with_folds["fold"] == k]
        yield k, train, val


def holdout_mask(df_with_folds: pd.DataFrame) -> pd.Series:
    return df_with_folds["fold"] == HOLDOUT


def tail_mask(df: pd.DataFrame, tail_fraction: float = 0.2) -> pd.Series:
    """True for the last `tail_fraction` of each student's history (time-based test).
    Requires the `seq_idx` column produced by cleaning."""
    n = df.groupby("user_id")["seq_idx"].transform("size")
    cutoff = np.floor(n * (1 - tail_fraction))
    return df["seq_idx"] >= cutoff
