import numpy as np
import pandas as pd
import pytest

from tutor.policy.evaluate import paired_ci, run
from tutor.policy.heuristics import STRATEGIES, Heuristic, Oracle, select
from tutor.policy.q_learning import QPolicy, encode, n_states
from tutor.simulator.env import TutorEnv
from tutor.simulator.student_sim import skill_table

CFG = dict(horizon=20, mastery_threshold=0.95, ability_sd=0.3, prereq_penalty=0.25, n_train_students=200,
           n_episodes=4, alpha=0.2, gamma=0.97, eps_start=0.5, eps_end=0.1)
BASE = dict(forget=0.0, slip_add=0.0, guess_add=0.0, lr_mult=1.0)


@pytest.fixture
def table(tmp_path):
    rows = [{"skill_id": -1, "L0": .5, "T": .15, "S": .1, "G": .2, "n_seq": 0, "fitted": False}]
    rng = np.random.RandomState(0)
    for s in range(1, 7):
        rows.append({"skill_id": s, "L0": rng.uniform(.3, .7), "T": rng.uniform(.1, .3), "S": rng.uniform(.05, .2),
                     "G": rng.uniform(.1, .3), "n_seq": 100 + s, "fitted": True})
    path = tmp_path / "bkt.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return skill_table(path, 5, seed=1)


def test_skill_table_shapes_and_prereqs_point_backwards(table):
    t, prereq = table
    assert len(t) == 5 and len(prereq) == 5
    assert all(p < k for k, p in enumerate(prereq))


def test_skill_table_pads_when_few_skills(tmp_path):
    pd.DataFrame([{"skill_id": -1, "L0": .5, "T": .1, "S": .1, "G": .2, "n_seq": 0, "fitted": False},
                  {"skill_id": 1, "L0": .4, "T": .1, "S": .1, "G": .2, "n_seq": 50, "fitted": True}]) \
        .to_csv(tmp_path / "b.csv", index=False)
    t, _ = skill_table(tmp_path / "b.csv", 4)
    assert len(t) == 4


def test_env_same_seed_same_students(table):
    t, pr = table
    a, b = TutorEnv(t, pr, BASE, CFG, 100, seed=3), TutorEnv(t, pr, BASE, CFG, 100, seed=3)
    assert (a.pop.known == b.pop.known).all()


def test_belief_moves_with_answers_and_stays_in_range(table):
    t, pr = table
    env = TutorEnv(t, pr, BASE, CFG, 300, seed=0)
    rng = np.random.RandomState(0)
    for _ in range(15):
        env.step(select(env, "weakest", rng))
    assert (env.belief >= 0).all() and (env.belief <= 1).all()
    assert env.t == 15


def test_knowledge_never_lost_without_forgetting(table):
    t, pr = table
    env = TutorEnv(t, pr, BASE, CFG, 200, seed=0)
    rng = np.random.RandomState(0)
    prev = env.pop.known.copy()
    for _ in range(10):
        env.step(select(env, "curriculum", rng))
        assert (env.pop.known >= prev).all()
        prev = env.pop.known.copy()


def test_forgetting_can_lose_knowledge(table):
    t, pr = table
    env = TutorEnv(t, pr, dict(BASE, forget=0.2), CFG, 400, seed=0)
    start = env.pop.known.sum()
    for _ in range(20):
        env.step(np.zeros(env.n, int))
    assert env.pop.known[:, 1:].sum() < start


@pytest.mark.parametrize("name", STRATEGIES + ["random"])
def test_selectors_return_valid_skills(table, name):
    t, pr = table
    env = TutorEnv(t, pr, BASE, CFG, 50, seed=0)
    a = select(env, name, np.random.RandomState(0))
    assert a.shape == (50,) and a.min() >= 0 and a.max() < env.K


def test_policy_ordering_random_below_oracle(table):
    t, pr = table
    r = run(Heuristic("random"), t, pr, BASE, CFG, 600, seed=5)
    o = run(Oracle(), t, pr, BASE, CFG, 600, seed=5)
    assert o["mastery"].mean() > r["mastery"].mean()


def test_same_students_for_every_policy(table):
    t, pr = table
    a = run(Heuristic("weakest"), t, pr, BASE, CFG, 100, seed=9)
    b = run(Heuristic("weakest"), t, pr, BASE, CFG, 100, seed=9)
    assert np.allclose(a["mastery"], b["mastery"])


def test_state_encoding_in_range_and_q_trains(table):
    t, pr = table
    env = TutorEnv(t, pr, BASE, CFG, 100, seed=0)
    s = encode(env)
    assert s.min() >= 0 and s.max() < n_states(env.K)
    q = QPolicy(env.K)
    hist = q.train(t, pr, [BASE], CFG, seed=0)
    assert len(hist) == CFG["n_episodes"] and np.abs(q.Q).sum() > 0
    res = run(q, t, pr, BASE, CFG, 100, seed=1)
    assert res["mastery"].shape == (100,)


def test_paired_ci_zero_for_identical():
    x = np.random.RandomState(0).rand(100)
    d, lo, hi = paired_ci(x, x)
    assert d == 0 and lo == 0 and hi == 0
