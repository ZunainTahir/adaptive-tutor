"""Past-only features.

Rule: the features of an interaction may use only EARLIER interactions of the same student
(and, for item difficulty, only labels from training students). Nothing from the current row's
outcome (correct, attempt_count, hint_count, response time of this attempt) may enter.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "u_n", "u_logn", "u_acc", "u_last1", "u_last3", "u_last5", "u_streak",
    "us_n", "us_succ", "us_fail", "us_acc", "us_last", "us_gap", "us_first",
]
TIME_FEATURES = ["u_prev_logt", "u_mean_logt"]
ITEM_FEATURES = ["s_diff", "p_diff", "p_logn"]


def user_feature_cols(df: pd.DataFrame):
    return BASE_FEATURES + [c for c in TIME_FEATURES if c in df.columns]


def build_user_features(df: pd.DataFrame, prior: float = 0.66, m_user: float = 5.0,
                        m_us: float = 3.0) -> pd.DataFrame:
    """Add student-history features. Returns a new frame sorted by (user_id, seq_idx) with a fresh index.

    u_*  : the student's whole history before this row
    us_* : the student's history on this row's skill before this row
    """
    d = df.sort_values(["user_id", "seq_idx"], kind="stable").reset_index(drop=True)
    y = d["correct"].astype(float)
    uid = d["user_id"]
    gu = y.groupby(uid)

    # --- whole-history features ---
    d["u_n"] = d.groupby("user_id").cumcount().astype(float)
    d["u_logn"] = np.log1p(d["u_n"])
    prev_sum = gu.cumsum() - y                       # sum of correct BEFORE this row
    d["u_acc"] = (prev_sum + prior * m_user) / (d["u_n"] + m_user)

    prev = gu.shift(1)                               # previous outcome (NaN on first row)
    d["u_last1"] = prev.fillna(prior)
    for k in (3, 5):
        r = prev.groupby(uid).rolling(k, min_periods=1).mean().reset_index(level=0, drop=True)
        d[f"u_last{k}"] = r.reindex(d.index).fillna(prior)

    pc = prev.fillna(0.0)
    block = (pc == 0).astype(int).groupby(uid).cumsum()   # new block after every wrong answer
    d["u_streak"] = pc.groupby([uid, block]).cumsum()      # correct answers in a row, ending just before this row

    # --- per-skill features ---
    gus = d.groupby(["user_id", "skill_id"])
    d["us_n"] = gus.cumcount().astype(float)
    d["us_succ"] = (gus["correct"].cumsum() - d["correct"]).astype(float)
    d["us_fail"] = d["us_n"] - d["us_succ"]
    d["us_acc"] = (d["us_succ"] + d["u_acc"] * m_us) / (d["us_n"] + m_us)
    d["us_last"] = gus["correct"].shift(1).astype(float).fillna(d["u_acc"])
    d["us_gap"] = (d["seq_idx"] - gus["seq_idx"].shift(1)).fillna(0.0)
    d["us_first"] = (d["us_n"] == 0).astype(float)

    # --- timing (previous attempts only) ---
    if "ms_first_response" in d.columns:
        lt = np.log1p(pd.to_numeric(d["ms_first_response"], errors="coerce").clip(lower=0)).fillna(0.0)
        glt = lt.groupby(uid)
        d["u_prev_logt"] = glt.shift(1).fillna(0.0)
        d["u_mean_logt"] = ((glt.cumsum() - lt) / d["u_n"].replace(0, np.nan)).fillna(0.0)
    return d


# ---------------------------------------------------------------- item difficulty (label-based)
@dataclass
class ItemStats:
    prior: float
    m_problem: float
    m_skill: float
    skill: pd.DataFrame      # index skill_id, columns sum/count
    problem: pd.DataFrame    # index problem_id, columns sum/count


def fit_item_stats(train: pd.DataFrame, prior: float, m_problem: float = 10, m_skill: float = 20) -> ItemStats:
    """Count correct answers per skill and per problem using TRAINING rows only."""
    return ItemStats(
        prior, m_problem, m_skill,
        train.groupby("skill_id")["correct"].agg(["sum", "count"]),
        train.groupby("problem_id")["correct"].agg(["sum", "count"]),
    )


def apply_item_stats(df: pd.DataFrame, st: ItemStats) -> pd.DataFrame:
    """Smoothed difficulty: skill shrinks to the prior, problem shrinks to its skill. Unseen items -> prior."""
    s_sum = df["skill_id"].map(st.skill["sum"]).fillna(0.0)
    s_cnt = df["skill_id"].map(st.skill["count"]).fillna(0.0)
    s_diff = (s_sum + st.prior * st.m_skill) / (s_cnt + st.m_skill)
    p_sum = df["problem_id"].map(st.problem["sum"]).fillna(0.0)
    p_cnt = df["problem_id"].map(st.problem["count"]).fillna(0.0)
    p_diff = (p_sum + s_diff * st.m_problem) / (p_cnt + st.m_problem)
    return pd.DataFrame({"s_diff": s_diff, "p_diff": p_diff, "p_logn": np.log1p(p_cnt)}, index=df.index)


def oof_item_features(train: pd.DataFrame, prior: float, m_problem: float = 10, m_skill: float = 20,
                      n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Item features for TRAINING rows, computed out-of-fold by student group.

    A student's own answers never enter their own item features, so the model cannot memorise labels.
    """
    users = np.array(sorted(train["user_id"].unique()))
    np.random.RandomState(seed).shuffle(users)
    parts = []
    for group in np.array_split(users, n_splits):
        in_group = train["user_id"].isin(group)
        st = fit_item_stats(train[~in_group], prior, m_problem, m_skill)
        parts.append(apply_item_stats(train[in_group], st))
    return pd.concat(parts).loc[train.index]
