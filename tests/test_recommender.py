import numpy as np
import pandas as pd
import pytest

from tutor.recommender.collaborative import UserKNN
from tutor.recommender.common import evaluate, first_attempts, split_per_student
from tutor.recommender.content_based import ContentBased, Popularity
from tutor.recommender.latent_factor import ALS


@pytest.fixture
def interactions():
    rng = np.random.RandomState(0)
    rows, order = [], 0
    ability = rng.normal(0, 1, 80)
    diff = rng.normal(0, 1, 60)
    for u in range(80):
        for p in rng.choice(60, 30, replace=False):
            pc = 1 / (1 + np.exp(-(0.8 + ability[u] - diff[p])))
            rows.append(dict(order_id=order, user_id=u + 1, problem_id=p + 1, skill_id=p % 5 + 1,
                             correct=int(rng.rand() < pc)))
            order += 1
    return pd.DataFrame(rows)


def test_first_attempts_unique(interactions):
    d = first_attempts(pd.concat([interactions, interactions.iloc[:50]]), min_problems=5)
    assert not d.duplicated(["u", "i"]).any()


def test_split_disjoint_and_every_student_tested(interactions):
    d = first_attempts(interactions, 5)
    tr, te = split_per_student(d, 0.2, seed=1)
    assert len(tr) + len(te) == len(d)
    assert set(te["u"]) == set(d["u"])
    assert not set(zip(tr["u"], tr["i"])) & set(zip(te["u"], te["i"]))


@pytest.mark.parametrize("model", [Popularity(), ContentBased(), UserKNN(k=10), ALS(factors=4, iters=4)])
def test_models_predict_probabilities(interactions, model):
    d = first_attempts(interactions, 5)
    tr, te = split_per_student(d, 0.2, seed=1)
    p = model.fit(tr).predict(te)
    assert len(p) == len(te) and np.isfinite(p).all() and (p > 0).all() and (p < 1).all()


def test_personalised_models_beat_popularity(interactions):
    d = first_attempts(interactions, 5)
    tr, te = split_per_student(d, 0.2, seed=1)
    base = evaluate(te, Popularity().fit(tr).predict(te))["auc"]
    for m in [ContentBased(), ALS(factors=4, iters=6)]:
        assert evaluate(te, m.fit(tr).predict(te))["auc"] > base


def test_content_based_loo_equals_refit_without_row(interactions):
    d = first_attempts(interactions, 5)
    tr, _ = split_per_student(d, 0.2, seed=1)
    full = ContentBased().fit(tr)
    loo = full._features(tr, True)
    for r in [0, 7, 100]:
        without = ContentBased().fit(tr.drop(index=r).reset_index(drop=True))
        assert np.allclose(loo[r], without._features(tr.iloc[[r]], False)[0])


def test_unseen_problem_falls_back(interactions):
    d = first_attempts(interactions, 5)
    tr, te = split_per_student(d, 0.2, seed=1)
    te = te.copy()
    te.loc[te.index[0], "i"] = 10_000
    for m in [Popularity(), UserKNN(k=10), ALS(factors=4, iters=3)]:
        p = m.fit(tr).predict(te)
        assert np.isfinite(p).all()
