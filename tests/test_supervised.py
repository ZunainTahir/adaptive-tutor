import numpy as np
import pytest

from tutor.config import load_config
from tutor.data.splits import assign_student_splits, attach_folds
from tutor.evaluation.importance import permutation_importance
from tutor.evaluation.protocol import cross_validate
from tutor.features.build_features import ITEM_FEATURES, build_user_features
from tutor.models.supervised import model_zoo


@pytest.fixture
def df(clean_df):
    d = attach_folds(clean_df, assign_student_splits(clean_df, 5, 0.15, seed=1))
    return build_user_features(d, prior=0.66)


@pytest.fixture
def cfg():
    return load_config()


def test_every_model_returns_valid_probabilities(df, cfg):
    users = sorted(df["user_id"].unique())
    va_mask = df["user_id"].isin(users[:10])
    zoo = model_zoo(cfg, with_rbf=True)
    assert len(zoo) == 9
    for name, make in zoo.items():
        p = make().fit(df[~va_mask]).predict(df[va_mask])
        assert len(p) == va_mask.sum(), name
        assert np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any(), name


def test_predict_uses_only_training_item_stats(df, cfg):
    users = sorted(df["user_id"].unique())
    va_mask = df["user_id"].isin(users[:10])
    m = model_zoo(cfg)["Logistic regression"]().fit(df[~va_mask])
    va = df[va_mask]
    p1 = m.predict(va)
    flipped = va.assign(correct=1 - va["correct"])        # validation labels must not matter
    # past-only features are fixed columns, item stats come from training students: same predictions
    assert np.allclose(p1, m.predict(flipped))


def test_cross_validate_with_a_model(df, cfg):
    cv, oof = cross_validate(model_zoo(cfg)["Decision tree"], df, 0.2)
    assert len(cv) == 5 and cv["auc"].between(0, 1).all()
    assert oof[df["fold"] != -1].notna().all() and oof[df["fold"] == -1].isna().all()


def test_permutation_importance_covers_all_features(df, cfg):
    users = sorted(df["user_id"].unique())
    va_mask = df["user_id"].isin(users[:15])
    m = model_zoo(cfg)["Decision tree"]().fit(df[~va_mask])
    base, imp = permutation_importance(m, df[va_mask], n_repeats=2)
    assert 0 <= base <= 1
    assert set(imp["feature"]) == set(m.cols + ITEM_FEATURES)
