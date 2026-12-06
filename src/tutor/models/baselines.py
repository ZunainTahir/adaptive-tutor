"""Baselines. Every model has fit(train_df) and predict(df) -> P(correct).

Input frames come from build_user_features(), so they already hold the past-only columns.
"""
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from tutor.features.build_features import apply_item_stats, fit_item_stats


class MajorityClass:
    name = "Majority class"

    def fit(self, train):
        self.p = float(train["correct"].mean())
        return self

    def predict(self, df):
        return np.full(len(df), self.p)


class PerStudentMean:
    """Smoothed running accuracy of the student, using earlier answers only."""
    name = "Per-student mean (past only)"

    def fit(self, train):
        return self

    def predict(self, df):
        return df["u_acc"].to_numpy()


class PerSkillMean:
    name = "Per-skill mean"

    def __init__(self, m_skill=20):
        self.m_skill = m_skill

    def fit(self, train):
        self.stats = fit_item_stats(train, float(train["correct"].mean()), 10, self.m_skill)
        return self

    def predict(self, df):
        return apply_item_stats(df, self.stats)["s_diff"].to_numpy()


class PerProblemMean:
    name = "Per-problem mean"

    def __init__(self, m_problem=10, m_skill=20):
        self.m_problem, self.m_skill = m_problem, m_skill

    def fit(self, train):
        self.stats = fit_item_stats(train, float(train["correct"].mean()), self.m_problem, self.m_skill)
        return self

    def predict(self, df):
        return apply_item_stats(df, self.stats)["p_diff"].to_numpy()


class PFA:
    """Performance Factors Analysis (Pavlik et al., 2009): logistic regression where each skill has
    its own intercept and its own weights on the student's earlier successes and failures on it."""
    name = "PFA (logistic)"

    def __init__(self, C=1.0, max_iter=300):
        self.C, self.max_iter = C, max_iter

    def _design(self, df):
        idx = df["skill_id"].map(self.skill_index)
        known = idx.notna().to_numpy()
        rows = np.arange(len(df))[known]
        cols = idx[known].astype(int).to_numpy()
        shape = (len(df), len(self.skill_index))
        succ = np.log1p(df["us_succ"].to_numpy())[known]
        fail = np.log1p(df["us_fail"].to_numpy())[known]
        ones = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
        s = sparse.csr_matrix((succ, (rows, cols)), shape=shape)
        f = sparse.csr_matrix((fail, (rows, cols)), shape=shape)
        return sparse.hstack([ones, s, f]).tocsr()

    def fit(self, train):
        skills = sorted(train["skill_id"].unique())
        self.skill_index = {s: i for i, s in enumerate(skills)}
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.clf.fit(self._design(train), train["correct"].to_numpy())
        return self

    def predict(self, df):
        return self.clf.predict_proba(self._design(df))[:, 1]
