"""Tabular Q-learning over a small set of meta-actions (which heuristic to follow for the next question).

State (243 cells): number of skills believed mastered (0..K), weakest unmastered belief (3 bins), last two answers
(wrong-wrong / mixed / right-right), progress through the session (3 bins). Reward comes from the simulator."""
import numpy as np

from tutor.policy.heuristics import STRATEGIES, select
from tutor.simulator.env import TutorEnv


def encode(env):
    K = env.K
    nm = env.mastered_belief().sum(1)
    masked = np.where(env.mastered_belief(), 2.0, env.belief)
    low = masked.min(1)
    low_bin = np.digitize(low, [0.3, 0.7])
    streak = env.last.sum(1)                                     # 0 = wrong-wrong, 1 = mixed, 2 = right-right
    t_bin = min(2, int(3 * env.t / env.H))
    return ((nm * 3 + low_bin) * 3 + streak) * 3 + t_bin


def n_states(K):
    return (K + 1) * 27


class QPolicy:
    def __init__(self, K, actions=STRATEGIES, name="Q-learning"):
        self.actions, self.name = list(actions), name
        self.Q = np.zeros((n_states(K), len(self.actions)))
        self.visits = np.zeros_like(self.Q)

    def act(self, env, rng, eps=0.0):
        s = encode(env)
        a = np.argmax(self.Q[s], axis=1)
        if eps > 0:
            rand = rng.rand(env.n) < eps
            a = np.where(rand, rng.randint(0, len(self.actions), env.n), a)
        self._last_a = a
        out = np.zeros(env.n, int)
        for j, strat in enumerate(self.actions):
            m = a == j
            if m.any():
                out[m] = select(env, strat, rng)[m]
        return out

    def train(self, table, prereq, scenarios, cfg, seed=0, log=None):
        rng = np.random.RandomState(seed)
        n_ep, H = cfg["n_episodes"], cfg["horizon"]
        hist = []
        for ep in range(n_ep):
            eps = cfg["eps_start"] + (cfg["eps_end"] - cfg["eps_start"]) * ep / max(1, n_ep - 1)
            sc = scenarios[ep % len(scenarios)]
            env = TutorEnv(table, prereq, sc, cfg, cfg["n_train_students"], seed=10_000 + seed * 1000 + ep)
            total = np.zeros(env.n)
            for _ in range(H):
                s = encode(env)
                skill = self.act(env, rng, eps)
                a = self._last_a
                r, _ = env.step(skill)
                s2 = encode(env)
                target = r + cfg["gamma"] * self.Q[s2].max(1)
                delta = np.zeros_like(self.Q)
                cnt = np.zeros_like(self.Q)
                np.add.at(delta, (s, a), target - self.Q[s, a])
                np.add.at(cnt, (s, a), 1.0)
                self.Q += cfg["alpha"] * np.divide(delta, cnt, out=np.zeros_like(delta), where=cnt > 0)
                self.visits += cnt
                total += r
            hist.append(float(env.known_fraction().mean()))
            if log and (ep % 10 == 0 or ep == n_ep - 1):
                log.info("   episode %3d  eps %.2f  known %.3f", ep, eps, hist[-1])
        return hist

    def policy_table(self):
        import pandas as pd
        seen = self.visits.sum(1) > 0
        return pd.DataFrame({"state": np.where(seen)[0], "best_action": [self.actions[i] for i in self.Q[seen].argmax(1)],
                             "visits": self.visits[seen].sum(1)})
