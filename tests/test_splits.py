import numpy as np

from tutor.data.splits import (HOLDOUT, assign_student_splits, attach_folds, holdout_mask, iter_folds,
                               tail_mask)


def test_every_student_assigned_exactly_once(clean_df):
    a = assign_student_splits(clean_df, 5, 0.15, seed=1)
    assert a["user_id"].is_unique
    assert set(a["user_id"]) == set(clean_df["user_id"])


def test_folds_have_no_student_overlap(clean_df):
    a = assign_student_splits(clean_df, 5, 0.15, seed=1)
    full = attach_folds(clean_df, a)
    hold_users = set(full.loc[holdout_mask(full), "user_id"])
    assert len(hold_users) > 0
    for k, tr, va in iter_folds(full):
        tr_users, va_users = set(full.loc[tr, "user_id"]), set(full.loc[va, "user_id"])
        assert tr_users.isdisjoint(va_users)
        assert hold_users.isdisjoint(tr_users) and hold_users.isdisjoint(va_users)


def test_five_folds_cover_non_holdout(clean_df):
    a = assign_student_splits(clean_df, 5, 0.15, seed=1)
    assert sorted(f for f in a["fold"].unique() if f != HOLDOUT) == [0, 1, 2, 3, 4]


def test_deterministic_with_seed(clean_df):
    a = assign_student_splits(clean_df, 5, 0.15, seed=7)
    b = assign_student_splits(clean_df, 5, 0.15, seed=7)
    c = assign_student_splits(clean_df, 5, 0.15, seed=8)
    assert a.equals(b)
    assert not a.equals(c)


def test_tail_is_after_head_for_every_student(clean_df):
    m = tail_mask(clean_df, 0.2)
    for _, g in clean_df.groupby("user_id"):
        gm = m.loc[g.index]
        if gm.any() and (~gm).any():
            assert g.loc[gm, "seq_idx"].min() > g.loc[~gm, "seq_idx"].max()
        assert gm.sum() >= 1
    assert 0.1 < m.mean() < 0.3
