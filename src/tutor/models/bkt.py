"""Bayesian Knowledge Tracing (Corbett and Anderson, 1995), one 2-state hidden Markov model per skill.

Hidden state: the student KNOWS the skill or not. Parameters per skill:
    L0 = P(known before the first question)     T = P(learn after each question; no forgetting)
    S  = P(wrong | known)  (slip)               G = P(correct | unknown)  (guess)
Parameters are fitted with EM (Baum-Welch), vectorised over all students' sequences of a skill.
Input frames must be in chronological order within each (user_id, skill_id), e.g. from build_user_features().
"""
import numpy as np
import pandas as pd

DEFAULT = (0.3, 0.15, 0.1, 0.2)                       # L0, T, S, G
BOUNDS = [(0.02, 0.98), (0.01, 0.6), (0.01, 0.3), (0.01, 0.4)]   # keeps the model identifiable (no S, G > 0.5)
NAMES = ["L0", "T", "S", "G"]


def _clip(v, b):
    return float(min(max(v, b[0]), b[1]))


def em_fit(O, init=DEFAULT, n_iter=25, tol=1e-4):
    """Fit (L0, T, S, G) on a matrix O of shape (n_sequences, max_len); entries 1/0 = correct/wrong, -1 = padding."""
    L0, T, S, G = init
    valid = O >= 0
    o1 = O == 1
    o0 = valid & ~o1
    n, m = O.shape
    for _ in range(n_iter):
        e_k = np.where(valid, np.where(o1, 1 - S, S), 1.0)     # P(obs | known); padding contributes 1
        e_u = np.where(valid, np.where(o1, G, 1 - G), 1.0)     # P(obs | unknown)
        a_u, a_k, c = np.empty((n, m)), np.empty((n, m)), np.empty((n, m))
        pu, pk = (1 - L0) * e_u[:, 0], L0 * e_k[:, 0]
        c[:, 0] = pu + pk
        a_u[:, 0], a_k[:, 0] = pu / c[:, 0], pk / c[:, 0]
        for t in range(1, m):                                   # scaled forward pass
            prior_k = a_k[:, t - 1] + a_u[:, t - 1] * T
            prior_u = a_u[:, t - 1] * (1 - T)
            pu, pk = prior_u * e_u[:, t], prior_k * e_k[:, t]
            c[:, t] = pu + pk
            a_u[:, t], a_k[:, t] = pu / c[:, t], pk / c[:, t]
        b_u, b_k = np.ones((n, m)), np.ones((n, m))
        for t in range(m - 2, -1, -1):                          # scaled backward pass
            nu, nk = e_u[:, t + 1] * b_u[:, t + 1], e_k[:, t + 1] * b_k[:, t + 1]
            b_u[:, t] = ((1 - T) * nu + T * nk) / c[:, t + 1]
            b_k[:, t] = nk / c[:, t + 1]
        g_u, g_k = a_u * b_u, a_k * b_k                         # posterior state probabilities
        xi = a_u[:, :-1] * T * e_k[:, 1:] * b_k[:, 1:] / c[:, 1:]   # P(unknown at t, known at t+1)
        nxt = valid[:, 1:]
        new = (
            _clip(g_k[:, 0].mean(), BOUNDS[0]),
            _clip((xi * nxt).sum() / max((g_u[:, :-1] * nxt).sum(), 1e-9), BOUNDS[1]),
            _clip((g_k * o0).sum() / max((g_k * valid).sum(), 1e-9), BOUNDS[2]),
            _clip((g_u * o1).sum() / max((g_u * valid).sum(), 1e-9), BOUNDS[3]),
        )
        done = max(abs(a - b) for a, b in zip(new, (L0, T, S, G))) < tol
        L0, T, S, G = new
        if done:
            break
    return (L0, T, S, G)


class BKT:
    name = "BKT (per-skill)"

    def __init__(self, max_len=25, n_iter=25, min_seqs=30, max_pool=20000, seed=42):
        self.max_len, self.n_iter, self.min_seqs, self.max_pool, self.seed = max_len, n_iter, min_seqs, max_pool, seed

    def _sequences(self, df):
        g = df.groupby(["user_id", "skill_id"], sort=False)
        k, sid = g.cumcount().to_numpy(), g.ngroup().to_numpy()
        keep = k < self.max_len                                  # early opportunities carry most of the learning
        M = np.full((sid.max() + 1, self.max_len), -1, dtype=np.int8)
        M[sid[keep], k[keep]] = df["correct"].to_numpy()[keep]
        skill_of = np.empty(sid.max() + 1, dtype=df["skill_id"].dtype)
        skill_of[sid] = df["skill_id"].to_numpy()
        return M, skill_of

    def fit(self, train):
        M, skill_of = self._sequences(train)
        rng = np.random.RandomState(self.seed)
        pool = rng.choice(len(M), min(len(M), self.max_pool), replace=False)
        self.pooled = em_fit(M[pool], DEFAULT, self.n_iter)      # fallback for rare or unseen skills
        rows = []
        for s in np.unique(skill_of):
            Ms = M[skill_of == s]
            ok = len(Ms) >= self.min_seqs
            p = em_fit(Ms, self.pooled, self.n_iter) if ok else self.pooled
            rows.append({"skill_id": s, **dict(zip(NAMES, p)), "n_seq": len(Ms), "fitted": ok})
        self.params = pd.DataFrame(rows).set_index("skill_id")
        return self

    def _row_params(self, skills):
        P = self.params.reindex(skills)
        return [P[n].fillna(self.pooled[i]).to_numpy() for i, n in enumerate(NAMES)]

    def predict_mastery(self, df):
        """Per row: bkt_mastery = P(known) BEFORE seeing this answer, bkt_pcorrect = P(correct).
        Uses only earlier answers of the same student on the same skill."""
        g = df.groupby(["user_id", "skill_id"], sort=False)
        gid, k = g.ngroup().to_numpy(), g.cumcount().to_numpy()
        L0, T, S, G = self._row_params(df["skill_id"].to_numpy())
        y = df["correct"].to_numpy()
        mastery = np.empty(len(df))
        state = np.zeros(gid.max() + 1)
        order = np.argsort(k, kind="stable")
        bounds = np.searchsorted(k[order], np.arange(k.max() + 2))
        for step in range(k.max() + 1):                          # one vectorised update per opportunity number
            idx = order[bounds[step]:bounds[step + 1]]
            prior = L0[idx] if step == 0 else state[gid[idx]]
            mastery[idx] = prior
            pc = prior * (1 - S[idx]) + (1 - prior) * G[idx]
            post = np.where(y[idx] == 1, prior * (1 - S[idx]) / pc, prior * S[idx] / (1 - pc))
            state[gid[idx]] = post + (1 - post) * T[idx]
        pcorrect = mastery * (1 - S) + (1 - mastery) * G
        return pd.DataFrame({"bkt_mastery": mastery, "bkt_pcorrect": pcorrect}, index=df.index)

    def predict(self, df):
        return self.predict_mastery(df)["bkt_pcorrect"].to_numpy()

    def save(self, path):
        pooled = pd.DataFrame([{"skill_id": -1, **dict(zip(NAMES, self.pooled)), "n_seq": 0, "fitted": False}])
        pd.concat([pooled, self.params.reset_index()]).to_csv(path, index=False)

    @classmethod
    def load(cls, path):
        d = pd.read_csv(path)
        b = cls()
        b.pooled = tuple(d.loc[d.skill_id == -1, NAMES].iloc[0])
        b.params = d[d.skill_id != -1].set_index("skill_id")
        return b


def oof_bkt(train, n_splits=5, seed=42, **kw):
    """Mastery features for TRAINING rows with parameters fitted on the other student groups only."""
    users = np.array(sorted(train["user_id"].unique()))
    np.random.RandomState(seed).shuffle(users)
    parts = []
    for group in np.array_split(users, n_splits):
        in_group = train["user_id"].isin(group)
        parts.append(BKT(seed=seed, **kw).fit(train[~in_group]).predict_mastery(train[in_group]))
    return pd.concat(parts).loc[train.index]
