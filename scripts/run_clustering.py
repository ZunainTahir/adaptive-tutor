"""Phase 4b: segment students into learner types.

Run from the project root:  python scripts/run_clustering.py            (optional: --k 4 to force k)
Uses the non-holdout students only.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from tutor.config import load_config
from tutor.data.splits import HOLDOUT, attach_folds
from tutor.models.clustering import (choose_k, fit_all, kmeans_stability, prepare, profiles, select_k,
                                     student_features)
from tutor.utils import get_logger, save_json, set_seed

log = get_logger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    p, c = cfg["paths"], cfg["clustering"]
    out = p["results_table"].parent

    df = pd.read_csv(p["clean_csv"])
    df = attach_folds(df, pd.read_csv(p["splits_csv"]))
    df = df[df["fold"] != HOLDOUT]

    feats = student_features(df)
    log.info("Student features: %d students x %d features", *feats.shape)
    Z, X, pca = prepare(feats)
    log.info("PCA keeps %d components (%.1f%% variance)", X.shape[1], 100 * pca.explained_variance_ratio_.sum())

    sel = select_k(X, c["k_min"], c["k_max"], cfg["seed"])
    sel.to_csv(out / "cluster_model_selection.csv", index=False)
    k = args.k or choose_k(sel, *c["k_choice"])
    log.info("Chosen k = %d", k)

    labels = fit_all(X, k, cfg["seed"])
    res = feats.copy()
    for name, lab in labels.items():
        res[name] = lab
    res.reset_index().to_csv(out / "students_clusters.csv", index=False)
    profiles(feats, labels["kmeans"]).to_csv(out / "cluster_profiles.csv")

    summary = {
        "k": k, "pca_components": int(X.shape[1]),
        "kmeans_stability_ari": kmeans_stability(X, k, c["n_seeds"]),
        "ari_kmeans_vs_hier": adjusted_rand_score(labels["kmeans"], labels["hier"]),
        "ari_kmeans_vs_gmm": adjusted_rand_score(labels["kmeans"], labels["gmm"]),
    }
    save_json(summary, out / "cluster_summary.json")

    print("\n=== MODEL SELECTION ===")
    print(sel.round(3).to_string(index=False))
    print("\n=== SUMMARY ===")
    for key, v in summary.items():
        print(f"{key:24s} {v:.3f}" if isinstance(v, float) else f"{key:24s} {v}")
    print("\n=== K-MEANS PROFILES ===")
    print(profiles(feats, labels["kmeans"]).round(3).to_string())


if __name__ == "__main__":
    main()
