import numpy as np
import pandas as pd

from tutor.data.splits import assign_student_splits, attach_folds
from tutor.evaluation.protocol import cross_validate, summarise
from tutor.evaluation.results import append_results
from tutor.features.build_features import build_user_features
from tutor.models.baselines import PFA, MajorityClass, PerProblemMean, PerSkillMean, PerStudentMean

PRIOR = 0.66


def prepared(clean_df):
    df = attach_folds(clean_df, assign_student_splits(clean_df, 5, 0.15, seed=1))
    return build_user_features(df, prior=PRIOR)


def test_every_baseline_returns_valid_probabilities(clean_df):
    df = prepared(clean_df)
    users = sorted(df["user_id"].unique())
    tr, va = df[~df["user_id"].isin(users[:10])], df[df["user_id"].isin(users[:10])]
    for make in (MajorityClass, PerStudentMean, PerSkillMean, PerProblemMean, PFA):
        p = make().fit(tr).predict(va)
        assert len(p) == len(va)
        assert np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any()


def test_per_student_mean_equals_past_only_feature(clean_df):
    df = prepared(clean_df)
    assert np.allclose(PerStudentMean().predict(df), df["u_acc"])


def test_pfa_handles_unseen_skill(clean_df):
    df = prepared(clean_df)
    train = df[df["skill_id"] != df["skill_id"].iloc[0]]
    test = df.head(20)
    p = PFA().fit(train).predict(test)
    assert len(p) == 20 and not np.isnan(p).any()


def test_cross_validate_never_touches_holdout(clean_df):
    df = prepared(clean_df)
    cv, oof = cross_validate(MajorityClass, df, 0.2)
    assert len(cv) == 5
    assert oof[df["fold"] == -1].isna().all()          # holdout students get no prediction
    assert oof[df["fold"] != -1].notna().all()


def test_results_table_replaces_rerun(tmp_path, clean_df):
    df = prepared(clean_df)
    cv, _ = cross_validate(MajorityClass, df, 0.2)
    row = summarise("Majority class", cv, "t")
    path = tmp_path / "results.csv"
    append_results([row], path)
    t = append_results([row], path)
    assert len(t) == 1
    t = append_results([summarise("Other", cv, "t")], path)
    assert len(t) == 2
