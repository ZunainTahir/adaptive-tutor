"""The most important tests of the project: a feature must never see its own row's outcome or any later one."""
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tutor.features.build_features import build_user_features, oof_item_features, user_feature_cols

PRIOR = 0.66


def flip_labels_from(df, user, t):
    d = df.copy()
    m = (d["user_id"] == user) & (d["seq_idx"] >= t)
    d.loc[m, "correct"] = 1 - d.loc[m, "correct"]
    return d


@pytest.mark.parametrize("t", [0, 3, 8])
def test_future_labels_do_not_change_features(clean_df, t):
    base = build_user_features(clean_df, prior=PRIOR)
    cols = user_feature_cols(base)
    for user in sorted(clean_df["user_id"].unique())[:5]:
        alt = build_user_features(flip_labels_from(clean_df, user, t), prior=PRIOR)
        # rows allowed to change: this student's rows AFTER t. Everything else must be identical.
        keep = ~((base["user_id"] == user) & (base["seq_idx"] > t))
        assert_frame_equal(base.loc[keep, cols], alt.loc[keep, cols])


def test_current_row_outcome_columns_are_ignored(clean_df):
    base = build_user_features(clean_df, prior=PRIOR)
    cols = user_feature_cols(base)
    user, t = clean_df["user_id"].iloc[0], 5
    d = clean_df.copy()
    m = (d["user_id"] == user) & (d["seq_idx"] == t)
    for c in ["ms_first_response", "attempt_count", "hint_count"]:
        d.loc[m, c] = d.loc[m, c] + 9999
    alt = build_user_features(d, prior=PRIOR)
    keep = ~((base["user_id"] == user) & (base["seq_idx"] > t))   # later rows may use this attempt's timing
    assert_frame_equal(base.loc[keep, cols], alt.loc[keep, cols])


def test_oof_item_features_exclude_own_student(clean_df):
    kwargs = dict(prior=PRIOR, m_problem=10, m_skill=20, n_splits=5, seed=0)
    base = oof_item_features(clean_df, **kwargs)
    user = clean_df["user_id"].iloc[0]
    d = clean_df.copy()
    m = d["user_id"] == user
    d.loc[m, "correct"] = 1 - d.loc[m, "correct"]
    alt = oof_item_features(d, **kwargs)
    assert_frame_equal(base.loc[m], alt.loc[m])                  # own labels never reach own features
    assert not base.loc[~m].equals(alt.loc[~m])                  # sanity: other students' groups do see them
