import numpy as np
import pandas as pd

from tutor.features.build_features import build_user_features

PRIOR = 0.66


def tiny():
    return pd.DataFrame({
        "user_id": [1] * 6, "seq_idx": range(6), "order_id": range(6),
        "problem_id": [1, 2, 3, 4, 5, 6], "skill_id": [1] * 6, "correct": [1, 1, 0, 1, 1, 1],
    })


def test_hand_checked_values():
    f = build_user_features(tiny(), prior=PRIOR, m_user=5, m_us=3)
    assert f["u_n"].tolist() == [0, 1, 2, 3, 4, 5]
    assert f["u_last1"].tolist() == [PRIOR, 1, 1, 0, 1, 1]
    assert f["u_streak"].tolist() == [0, 1, 2, 0, 1, 2]
    assert f["us_succ"].tolist() == [0, 1, 2, 2, 3, 4]
    assert f["us_fail"].tolist() == [0, 0, 0, 1, 1, 1]
    assert f["us_first"].tolist() == [1, 0, 0, 0, 0, 0]
    assert np.isclose(f["u_acc"].iloc[0], PRIOR)
    assert np.isclose(f["u_acc"].iloc[1], (1 + PRIOR * 5) / (1 + 5))


def test_rolling_window_means():
    f = build_user_features(tiny(), prior=PRIOR)
    # row 4 looks at previous outcomes [1, 0, 1] (rows 1..3) for the last-3 mean
    assert np.isclose(f["u_last3"].iloc[4], (1 + 0 + 1) / 3)
    assert np.isclose(f["u_last3"].iloc[0], PRIOR)


def test_no_nans_and_same_rows(clean_df):
    f = build_user_features(clean_df, prior=PRIOR)
    assert len(f) == len(clean_df)
    cols = [c for c in f.columns if c.startswith(("u_", "us_"))]
    assert not f[cols].isna().any().any()


def test_skill_history_is_per_student_and_per_skill(clean_df):
    f = build_user_features(clean_df, prior=PRIOR)
    first = f.groupby(["user_id", "skill_id"]).head(1)
    assert (first["us_n"] == 0).all() and (first["us_first"] == 1).all()
