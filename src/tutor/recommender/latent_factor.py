"""Biased matrix factorisation fitted with alternating least squares:  y ~ mu + b_u + b_i + p_u . q_i"""
import numpy as np


class ALS:
    name = "Latent factor (biased ALS)"

    def __init__(self, factors=16, reg=8.0, iters=12, seed=42):
        self.f, self.reg, self.iters, self.seed = factors, reg, iters, seed

    @staticmethod
    def _solve(indptr, indices, vals, resid_base, other, reg):
        """Ridge solve for every row of one side. `other` holds the fixed factors with a leading bias column of 1s."""
        n = len(indptr) - 1
        out = np.zeros((n, other.shape[1]))
        eye = reg * np.eye(other.shape[1])
        eye[0, 0] = reg * 0.2                                  # bias is regularised less
        for r in range(n):
            a, b = indptr[r], indptr[r + 1]
            if a == b:
                continue
            X = other[indices[a:b]]
            out[r] = np.linalg.solve(X.T @ X + eye, X.T @ (vals[a:b] - resid_base[a:b]))
        return out

    def fit(self, train):
        rng = np.random.RandomState(self.seed)
        self.nu, self.ni = int(train["u"].max()) + 1, int(train["i"].max()) + 1
        u, i, y = train["u"].to_numpy(), train["i"].to_numpy(), train["correct"].to_numpy(float)
        self.mu = y.mean()
        P = 0.1 * rng.randn(self.nu, self.f)
        Q = 0.1 * rng.randn(self.ni, self.f)
        bu, bi = np.zeros(self.nu), np.zeros(self.ni)
        ou, oi = np.argsort(u, kind="stable"), np.argsort(i, kind="stable")
        ptr_u = np.r_[0, np.cumsum(np.bincount(u, minlength=self.nu))]
        ptr_i = np.r_[0, np.cumsum(np.bincount(i, minlength=self.ni))]
        for _ in range(self.iters):
            # users: unknowns are [b_u, p_u]; fixed item side is [1, q_i]; target is y - mu - b_i
            sol = self._solve(ptr_u, i[ou], y[ou], self.mu + bi[i[ou]], np.c_[np.ones(self.ni), Q], self.reg)
            bu, P = sol[:, 0], sol[:, 1:]
            sol = self._solve(ptr_i, u[oi], y[oi], self.mu + bu[u[oi]], np.c_[np.ones(self.nu), P], self.reg)
            bi, Q = sol[:, 0], sol[:, 1:]
        self.bu, self.bi, self.P, self.Q = bu, bi, P, Q
        return self

    def predict(self, test):
        u, i = test["u"].to_numpy(), test["i"].to_numpy()
        ok = i < self.ni
        ii = np.minimum(i, self.ni - 1)
        z = self.mu + self.bu[u] + np.where(ok, self.bi[ii], 0.0) + np.where(ok, (self.P[u] * self.Q[ii]).sum(1), 0.0)
        return np.clip(z, 1e-3, 1 - 1e-3)
