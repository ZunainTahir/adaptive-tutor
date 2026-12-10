"""A population of simulated students. Each student has a hidden knowledge state per skill that follows BKT dynamics
(learn on practice, slip, guess) with per-student heterogeneity. A skill can have one prerequisite: learning is slower
while the prerequisite is not yet known. The tutor never sees `known`; it only sees answers."""
import numpy as np
import pandas as pd

NAMES = ["L0", "T", "S", "G"]


def skill_table(params_csv, n_skills: int, seed: int = 42):
    """Take the n_skills best-supported fitted skills from bkt_params.csv; fall back to the pooled row.
    Returns (table with L0,T,S,G, prereq array). prereq[k] = index of an earlier skill or -1 (a fixed random DAG)."""
    d = pd.read_csv(params_csv)
    pooled = d[d["skill_id"] == -1]
    d = d[d["skill_id"] != -1]
    d = d[d["fitted"].astype(bool)] if d["fitted"].astype(bool).sum() >= n_skills else d
    d = d.sort_values("n_seq", ascending=False).head(n_skills).reset_index(drop=True)
    while len(d) < n_skills:                                  # pad with the pooled parameters if too few skills
        d = pd.concat([d, pooled.assign(skill_id=-1 - len(d))], ignore_index=True)
    rng = np.random.RandomState(seed)
    prereq = np.full(n_skills, -1)
    for k in range(1, n_skills):
        if rng.rand() < 0.7:
            prereq[k] = rng.randint(0, k)
    return d[["skill_id"] + NAMES].copy(), prereq


class StudentPopulation:
    def __init__(self, n, table, prereq, scenario, ability_sd=0.35, prereq_penalty=0.25, seed=0):
        rng = np.random.RandomState(seed)
        self.n, self.K = n, len(table)
        self.rng = rng
        self.prereq, self.penalty = np.asarray(prereq), prereq_penalty
        self.forget = scenario.get("forget", 0.0)
        ability = rng.lognormal(0.0, ability_sd, n)                       # learning-speed multiplier per student
        self.lr = (ability * scenario.get("lr_mult", 1.0))[:, None]
        L0, T = table["L0"].to_numpy()[None, :], table["T"].to_numpy()[None, :]
        S, G = table["S"].to_numpy()[None, :], table["G"].to_numpy()[None, :]
        self.T = np.clip(T * self.lr, 0.0, 0.95)
        self.S = np.broadcast_to(np.clip(S + scenario.get("slip_add", 0.0), 0.01, 0.6), (n, self.K))
        self.G = np.broadcast_to(np.clip(G + scenario.get("guess_add", 0.0), 0.01, 0.6), (n, self.K))
        p0 = np.clip(L0 * ability[:, None] ** 0.5, 0.01, 0.99)
        self.known = rng.rand(n, self.K) < p0
        self.rows = np.arange(n)

    def prereq_known(self):
        pk = np.ones((self.n, self.K), bool)
        has = self.prereq >= 0
        pk[:, has] = self.known[:, self.prereq[has]]
        return pk

    def answer_and_learn(self, skill):
        """Student answers one question on `skill` (array of length n). Returns (correct, was_known_before)."""
        r = self.rows
        was = self.known[r, skill].copy()
        p_correct = np.where(was, 1 - self.S[r, skill], self.G[r, skill])
        correct = self.rng.rand(self.n) < p_correct
        pk = self.prereq_known()[r, skill]
        t = self.T[r, skill] * np.where(pk, 1.0, self.penalty)
        learn = (~was) & (self.rng.rand(self.n) < t)
        self.expected_gain = np.where(was, 0.0, t)                       # noise-free learning signal for RL rewards
        if self.forget > 0:
            lose = self.known & (self.rng.rand(self.n, self.K) < self.forget)
            lose[r, skill] = False                                       # practising a skill protects it this step
            self.known &= ~lose
        self.known[r[learn], skill[learn]] = True
        return correct, was
