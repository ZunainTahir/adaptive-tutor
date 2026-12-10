"""Shared pieces for the recommenders: the student x problem matrix, a per-student holdout split, metrics."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score


def first_attempts(df: pd.DataFrame, min_problems: int = 10, max_users=None, seed: int = 42) -> pd.DataFrame:
    """One row per (student, problem): the first attempt. Re-indexes students/problems to 0..n-1."""
    d = df.sort_values(["user_id", "order_id"], kind="stable").drop_duplicates(["user_id", "problem_id"])
    d = d[d.groupby("user_id")["problem_id"].transform("size") >= min_problems]
    if max_users is not None and d["user_id"].nunique() > max_users:
        keep = np.random.RandomState(seed).choice(d["user_id"].unique(), max_users, replace=False)
        d = d[d["user_id"].isin(keep)]
    d = d[["user_id", "problem_id", "skill_id", "correct"]].copy()
    d["u"] = pd.factorize(d["user_id"])[0]
    d["i"] = pd.factorize(d["problem_id"])[0]
    return d.reset_index(drop=True)


def split_per_student(d: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42):
    """Hold out a random share of every student's problems. Returns (train, test); both keep u, i, skill_id."""
    rng = np.random.RandomState(seed)
    r = rng.rand(len(d))
    rank = pd.Series(r).groupby(d["u"].to_numpy()).rank(method="first").to_numpy()
    n = d.groupby("u")["u"].transform("size").to_numpy()
    test = rank <= np.maximum(1, np.floor(n * test_fraction))
    return d[~test].reset_index(drop=True), d[test].reset_index(drop=True)


def to_matrix(d: pd.DataFrame, n_users: int, n_items: int, col: str = "correct") -> sparse.csr_matrix:
    return sparse.csr_matrix((d[col].to_numpy(float), (d["u"], d["i"])), shape=(n_users, n_items))


def precision_at_n(test: pd.DataFrame, score: np.ndarray, n: int = 10) -> float:
    """Recommend, per student, the n held-out problems with the LOWEST predicted success (weakest spots).
    Precision = share of those the student really got wrong. Compared against the base rate."""
    t = test.assign(score=score)
    t = t.sort_values(["u", "score"], kind="stable")
    top = t.groupby("u").head(n)
    return float((1 - top["correct"]).mean())


def evaluate(test: pd.DataFrame, score: np.ndarray, n: int = 10) -> dict:
    score = np.clip(np.asarray(score, float), 1e-4, 1 - 1e-4)
    y = test["correct"].to_numpy()
    return {"auc": roc_auc_score(y, score), "rmse": float(np.sqrt(np.mean((y - score) ** 2))),
            f"weak_precision@{n}": precision_at_n(test, score, n),
            "weak_base_rate": float(1 - y.mean())}
