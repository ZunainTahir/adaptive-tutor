"""User-based collaborative filtering: students who behaved like you (on the same problems) predict what you will
get wrong. Similarity is cosine on residuals (answer minus problem mean), so easy problems do not dominate."""
import numpy as np
from scipy import sparse


class UserKNN:
    name = "User-kNN collaborative"

    def __init__(self, k=40, prior=0.66, m=10, shrink=10.0, chunk=500):
        self.k, self.prior, self.m, self.shrink, self.chunk = k, prior, m, shrink, chunk

    def fit(self, train):
        self.nu, self.ni = int(train["u"].max()) + 1, int(train["i"].max()) + 1
        u, i, y = train["u"].to_numpy(), train["i"].to_numpy(), train["correct"].to_numpy(float)
        M = sparse.csr_matrix((np.ones(len(u)), (u, i)), shape=(self.nu, self.ni))
        cnt = np.asarray(M.sum(0)).ravel()
        ysum = np.bincount(i, weights=y, minlength=self.ni)
        self.item = (ysum + self.prior * self.m) / (cnt + self.m)
        self.R = sparse.csr_matrix((y - self.item[i], (u, i)), shape=(self.nu, self.ni))
        self.M = M
        norm = np.sqrt(np.asarray(self.R.multiply(self.R).sum(1)).ravel()) + 1e-9
        self.Rn = sparse.diags(1 / norm) @ self.R
        co = (self.M @ self.M.T).tocsr()                       # number of shared problems
        self.co = co
        return self

    def _neighbours(self, rows):
        S = (self.Rn[rows] @ self.Rn.T).toarray()
        co = self.co[rows].toarray()
        S = S * (co / (co + self.shrink))                      # shrink similarities built on few shared problems
        S[np.arange(len(rows)), rows] = 0.0
        S[S < 0] = 0.0
        if self.k < S.shape[1]:
            thr = -np.partition(-S, self.k - 1, axis=1)[:, self.k - 1:self.k]
            S = np.where(S >= thr, S, 0.0)
        return sparse.csr_matrix(S)

    def predict(self, test):
        users = test["u"].to_numpy()
        items = test["i"].to_numpy()
        base = np.where(items < self.ni, self.item[np.minimum(items, self.ni - 1)], self.prior)
        out = base.copy()
        for start in range(0, self.nu, self.chunk):
            rows = np.arange(start, min(start + self.chunk, self.nu))
            sel = np.where(np.isin(users, rows))[0]
            if len(sel) == 0:
                continue
            W = self._neighbours(rows)
            num = (W @ self.R).tocsr()
            den = (W @ self.M).tocsr()
            ru = users[sel] - start
            pi = np.minimum(items[sel], self.ni - 1)
            n_ = np.asarray(num[ru, pi]).ravel()
            d_ = np.asarray(den[ru, pi]).ravel()
            out[sel] = base[sel] + np.where(d_ > 1e-9, n_ / np.maximum(d_, 1e-9), 0.0) * (d_ / (d_ + 1.0))
        return np.clip(out, 1e-3, 1 - 1e-3)
