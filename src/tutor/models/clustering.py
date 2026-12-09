"""Student segmentation: k-means, hierarchical (Ward) and Gaussian mixtures on behaviour features.

These segments DESCRIBE students from their whole history, so they are for analysis. To use a segment as a
prediction feature it would have to be computed from the history before each prediction (not done here).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def student_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per student describing how they work."""
    d = df.sort_values(["user_id", "seq_idx"])
    g = d.groupby("user_id")
    out = pd.DataFrame({"log_n": np.log1p(g.size()), "accuracy": g["correct"].mean()})
    late = d["seq_idx"] >= d.groupby("user_id")["seq_idx"].transform("size") / 2
    out["improvement"] = (d[late].groupby("user_id")["correct"].mean()
                          - d[~late].groupby("user_id")["correct"].mean()).reindex(out.index).fillna(0.0)
    out["n_skills_log"] = np.log1p(g["skill_id"].nunique())
    if "ms_first_response" in d.columns:
        lt = np.log1p(pd.to_numeric(d["ms_first_response"], errors="coerce").clip(lower=0)).fillna(0.0)
        out["mean_logt"] = lt.groupby(d["user_id"]).mean()
        out["std_logt"] = lt.groupby(d["user_id"]).std().fillna(0.0)
    if "attempt_count" in d.columns:
        out["log_attempts"] = np.log1p(g["attempt_count"].mean())     # a few students have huge attempt counts
    if "hint_count" in d.columns:
        out["hint_rate"] = (d["hint_count"] > 0).groupby(d["user_id"]).mean()
    return out


def prepare(features: pd.DataFrame, var=0.95, winsor=(1, 99)):
    """Clip each feature to its 1st-99th percentile (so a handful of extreme students cannot form their own
    cluster), standardise, then PCA keeping `var` of the variance. Returns (scaled, components, pca)."""
    A = features.to_numpy(dtype=float)
    lo, hi = np.percentile(A, winsor, axis=0)
    Z = StandardScaler().fit_transform(np.clip(A, lo, hi))
    pca = PCA(n_components=var, random_state=0).fit(Z)
    return Z, pca.transform(Z), pca


def select_k(X, k_min=2, k_max=8, seed=42) -> pd.DataFrame:
    """Compare k for the three algorithms: inertia and silhouette (k-means), silhouette (Ward), BIC and silhouette (GMM)."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        hc = AgglomerativeClustering(k, linkage="ward").fit(X)
        gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X)
        rows.append({"k": k, "kmeans_inertia": km.inertia_, "kmeans_silhouette": silhouette_score(X, km.labels_),
                     "kmeans_min_share": float(np.bincount(km.labels_).min() / len(X)),
                     "hier_silhouette": silhouette_score(X, hc.labels_), "gmm_bic": gm.bic(X),
                     "gmm_silhouette": silhouette_score(X, gm.predict(X))})
    return pd.DataFrame(rows)


def choose_k(sel: pd.DataFrame, lo=3, hi=6, min_share=0.05) -> int:
    """Best k-means silhouette inside [lo, hi], ignoring any k whose smallest cluster is under `min_share` of students."""
    r = sel[(sel["k"] >= lo) & (sel["k"] <= hi) & (sel["kmeans_min_share"] >= min_share)]
    if r.empty:
        r = sel[(sel["k"] >= lo) & (sel["k"] <= hi)]
    return int(r.loc[r["kmeans_silhouette"].idxmax(), "k"])


def fit_all(X, k, seed=42):
    return {
        "kmeans": KMeans(k, n_init=10, random_state=seed).fit_predict(X),
        "hier": AgglomerativeClustering(k, linkage="ward").fit_predict(X),
        "gmm": GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X).predict(X),
    }


def kmeans_stability(X, k, n_seeds=10) -> float:
    """Mean adjusted Rand index between a reference k-means run and runs from other random starts (1 = identical)."""
    ref = KMeans(k, n_init=1, random_state=0).fit_predict(X)
    return float(np.mean([adjusted_rand_score(ref, KMeans(k, n_init=1, random_state=s).fit_predict(X))
                          for s in range(1, n_seeds + 1)]))


def profiles(features: pd.DataFrame, labels) -> pd.DataFrame:
    """Mean of every original feature per cluster, with cluster size and share."""
    f = features.assign(cluster=np.asarray(labels))
    p = f.groupby("cluster").mean()
    p.insert(0, "students", f.groupby("cluster").size())
    p.insert(1, "share", p["students"] / p["students"].sum())
    return p
