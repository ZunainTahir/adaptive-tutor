import numpy as np
import pandas as pd
import pytest

from tutor.evaluation.bootstrap import bootstrap_auc, paired_auc_diff
from tutor.policy.heuristics import STRATEGIES, select
from tutor.policy.session import Session
from tutor.simulator.env import TutorEnv

CFG = dict(horizon=20, mastery_threshold=0.95, ability_sd=0.3, prereq_penalty=0.25)
BASE = dict(forget=0.0, slip_add=0.0, guess_add=0.0, lr_mult=1.0)


@pytest.fixture
def table():
    rng = np.random.RandomState(0)
    return pd.DataFrame({"skill_id": range(5), "L0": rng.uniform(.3, .7, 5), "T": rng.uniform(.1, .3, 5),
                         "S": rng.uniform(.05, .2, 5), "G": rng.uniform(.1, .3, 5)}), np.array([-1, 0, -1, 1, 2])


def test_session_belief_matches_environment_update(table):
    t, pr = table
    env = TutorEnv(t, pr, BASE, CFG, 50, seed=0)
    sess = Session(t, pr)
    skill = np.full(50, 2)
    _, correct = env.step(skill)
    sess.update(2, bool(correct[0]))
    assert np.isclose(sess.belief[0, 2], env.belief[0, 2])


def test_session_forgetting_fades_other_skills(table):
    t, pr = table
    s = Session(t, pr, teacher_forget=0.1)
    before = s.belief.copy()
    s.update(0, True)
    assert np.allclose(s.belief[0, 1:], before[0, 1:] * 0.9)


@pytest.mark.parametrize("name", STRATEGIES)
def test_heuristics_work_on_a_session(table, name):
    t, pr = table
    s = Session(t, pr)
    rng = np.random.RandomState(0)
    for _ in range(10):
        k = int(select(s, name, rng)[0])
        assert 0 <= k < s.K
        s.update(k, rng.rand() < 0.6)
    assert s.t == 10 and len(s.history) == 10


def test_correct_answers_raise_belief(table):
    t, pr = table
    s = Session(t, pr)
    b0 = s.belief[0, 0]
    for _ in range(3):
        s.update(0, True)
    assert s.belief[0, 0] > b0


def _data(n_users=60, per=30, seed=0):
    rng = np.random.RandomState(seed)
    users = np.repeat(np.arange(n_users), per)
    signal = rng.randn(len(users))
    y = (signal + rng.randn(len(users)) > 0).astype(int)
    return y, signal, users


def test_bootstrap_auc_interval_contains_estimate():
    y, p, u = _data()
    auc, lo, hi = bootstrap_auc(y, p, u, n_boot=100)
    assert lo <= auc <= hi and 0.5 < auc < 1


def test_paired_difference_zero_for_same_model_and_positive_for_better():
    y, p, u = _data()
    d0, lo0, hi0 = paired_auc_diff(y, p, p, u, n_boot=50)
    assert d0 == 0 and lo0 == 0 and hi0 == 0
    noisy = p + np.random.RandomState(1).randn(len(p)) * 2
    d, lo, hi = paired_auc_diff(y, p, noisy, u, n_boot=100)
    assert d > 0 and lo > 0
