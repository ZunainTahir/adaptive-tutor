"""Popularity baseline and a content-based recommender.

Content = what we know about the problem (its skill and difficulty). The student profile = the student's
accuracy on that skill. A small logistic regression blends them. Training rows use leave-one-out profiles so a
row never sees its own answer.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class Popularity:
    name = "Popularity (problem mean)"

    def __init__(self, prior=0.66, m=10):
        self.prior, self.m = prior, m

    def fit(self, train):
        g = train.groupby("i")["correct"].agg(["sum", "count"])
        self.item = ((g["sum"] + self.prior * self.m) / (g["count"] + self.m))
        return self

    def predict(self, test):
        return test["i"].map(self.item).fillna(self.prior).to_numpy()


class ContentBased:
    name = "Content-based (skill profile + difficulty)"

    def __init__(self, prior=0.66, m_item=10, m_user=3):
        self.prior, self.m_item, self.m_user = prior, m_item, m_user

    def _features(self, d, loo):
        us_sum, us_n = self.us_sum, self.us_n
        key = list(zip(d["u"], d["skill_id"]))
        s = np.array([us_sum.get(k, 0.0) for k in key])
        n = np.array([us_n.get(k, 0) for k in key], float)
        it_s = d["i"].map(self.i_sum).fillna(0).to_numpy()
        it_n = d["i"].map(self.i_n).fillna(0).to_numpy()
        if loo:
            y = d["correct"].to_numpy()
            s, n, it_s, it_n = s - y, n - 1, it_s - y, it_n - 1
        user_skill = (s + self.prior * self.m_user) / (n + self.m_user)
        item = (it_s + self.prior * self.m_item) / (it_n + self.m_item)
        return np.c_[_logit(user_skill), _logit(item), np.log1p(n)]

    def fit(self, train):
        g = train.groupby(["u", "skill_id"])["correct"].agg(["sum", "count"])
        self.us_sum, self.us_n = g["sum"].to_dict(), g["count"].to_dict()
        gi = train.groupby("i")["correct"].agg(["sum", "count"])
        self.i_sum, self.i_n = gi["sum"], gi["count"]
        self.lr = LogisticRegression(C=1.0, max_iter=500).fit(self._features(train, True), train["correct"])
        return self

    def predict(self, test):
        return self.lr.predict_proba(self._features(test, False))[:, 1]
