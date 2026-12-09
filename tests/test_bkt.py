import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tutor.models.bkt import BKT, em_fit, oof_bkt


def simulate(n=3000, length=15, L0=0.5, T=0.3, S=0.15, G=0.25, seed=0):
    rng = np.random.RandomState(seed)
    known = rng.rand(n) < L0
    O = np.zeros((n, length), dtype=int)
    for t in range(length):
        O[:, t] = rng.rand(n) < np.where(known, 1 - S, G)
        known = known | (rng.rand(n) < T)
    return O


def to_frame(O, skill=1):
    n, m = O.shape
    return pd.DataFrame({"user_id": np.repeat(np.arange(n), m), "seq_idx": np.tile(np.arange(m), n),
                         "skill_id": skill, "correct": O.ravel()})


def test_em_recovers_known_parameters():
    est = em_fit(simulate(), n_iter=60)
    for got, true in zip(est, (0.5, 0.3, 0.15, 0.25)):
        assert abs(got - true) < 0.08, (est, true)


def test_padding_is_ignored():
    O = simulate(n=500, length=12)
    padded = np.full((500, 20), -1, dtype=int)
    padded[:, :12] = O
    a, b = em_fit(O, n_iter=15), em_fit(padded, n_iter=15)
    assert np.allclose(a, b, atol=1e-6)


def test_fit_and_predict_on_frame():
    df = to_frame(simulate(n=800))
    b = BKT(max_len=15, min_seqs=30).fit(df)
    m = b.predict_mastery(df)
    assert len(m) == len(df) and m.notna().all().all()
    assert m["bkt_mastery"].between(0, 1).all() and m["bkt_pcorrect"].between(0, 1).all()
    first = m[df["seq_idx"] == 0]["bkt_mastery"]
    assert np.allclose(first, b.params.loc[1, "L0"])       # before any answer, mastery equals L0


def test_mastery_rises_after_correct_answers_and_falls_after_wrong():
    b = BKT()
    b.pooled = (0.3, 0.15, 0.1, 0.2)
    b.params = pd.DataFrame({"L0": [0.3], "T": [0.15], "S": [0.1], "G": [0.2]}, index=pd.Index([1], name="skill_id"))
    base = {"user_id": 1, "skill_id": 1}
    good = pd.DataFrame([{**base, "seq_idx": i, "correct": 1} for i in range(5)])
    bad = pd.DataFrame([{**base, "seq_idx": i, "correct": 0} for i in range(5)])
    mg, mb = b.predict_mastery(good)["bkt_mastery"].to_numpy(), b.predict_mastery(bad)["bkt_mastery"].to_numpy()
    assert np.all(np.diff(mg) > 0)
    assert mg[-1] > mb[-1]


def test_unseen_skill_uses_pooled_parameters(clean_df):
    b = BKT(min_seqs=10).fit(clean_df[clean_df["skill_id"] != clean_df["skill_id"].iloc[0]])
    m = b.predict_mastery(clean_df.head(30))
    assert m.notna().all().all()


def test_bkt_features_do_not_see_own_or_future_labels(clean_df):
    b = BKT(min_seqs=10).fit(clean_df)
    base = b.predict_mastery(clean_df)
    user, t = clean_df["user_id"].iloc[0], 4
    d = clean_df.copy()
    m = (d["user_id"] == user) & (d["seq_idx"] >= t)
    d.loc[m, "correct"] = 1 - d.loc[m, "correct"]
    alt = b.predict_mastery(d)
    keep = ~((clean_df["user_id"] == user) & (clean_df["seq_idx"] > t))
    assert_frame_equal(base[keep], alt[keep])


def test_oof_bkt_parameters_exclude_own_student(clean_df):
    kw = dict(n_splits=5, seed=0, min_seqs=10)
    base = oof_bkt(clean_df, **kw)
    user = clean_df["user_id"].iloc[0]
    d = clean_df.copy()
    own = d["user_id"] == user
    d.loc[own, "correct"] = 1 - d.loc[own, "correct"]
    alt = oof_bkt(d, **kw)
    first = own & (d.groupby(["user_id", "skill_id"]).cumcount() == 0)   # mastery before any answer = L0 only
    assert_frame_equal(base.loc[first], alt.loc[first])
    assert not base.loc[~own].equals(alt.loc[~own])                      # sanity: other groups do see this student
