"""Phase 6a: which feature groups matter? Student-level 5-fold CV, gradient boosting on subsets of
   user-history features / item-difficulty features / BKT mastery features.

BKT is fitted out-of-fold once per fold; every variant reuses the same matrices, so this is much cheaper than
refitting for each variant.

Run from the project root:  python scripts/run_ablation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.base import clone

from tutor.config import load_config
from tutor.data.splits import attach_folds, iter_folds, tail_mask
from tutor.evaluation.metrics import compute_metrics
from tutor.evaluation.results import append_results
from tutor.features.build_features import ITEM_FEATURES, build_user_features, fit_item_stats, user_feature_cols
from tutor.models.bkt import BKT
from tutor.models.supervised import BKT_FEATURES, bkt_boosting
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase6_ablation"


def variants(user, item, bkt):
    return {
        "All features": user + item + bkt,
        "- BKT mastery": user + item,
        "- item difficulty": user + bkt,
        "- user history": item + bkt,
        "User history only": user,
        "Item difficulty only": item,
        "BKT only": bkt,
    }


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    p, f = cfg["paths"], cfg["features"]
    df = attach_folds(pd.read_csv(p["clean_csv"]), pd.read_csv(p["splits_csv"]))
    df = build_user_features(df, f["prior_correct"], f["m_user"], f["m_user_skill"])
    tail = tail_mask(df, cfg["splits"]["tail_fraction"])
    folds = []
    for k, tr, va in iter_folds(df):
        log.info("Fold %s: building features (BKT out-of-fold)", k)
        train, val = df.loc[tr], df.loc[va]
        m = bkt_boosting(cfg)()
        m.cols = user_feature_cols(train)
        item = m._train_item(train)
        Xtr = pd.concat([train[m.cols], item[list(m.item_cols)]], axis=1)
        m.stats = fit_item_stats(train, m.prior, m.m_problem, m.m_skill)
        m._post_fit(train)
        Xva = pd.concat([val[m.cols], m._apply_item(val)[list(m.item_cols)]], axis=1)
        ytr, yva = train["correct"].to_numpy(), val["correct"].to_numpy()
        t = tail.loc[va].to_numpy()
        for name, cols in variants(list(m.cols), list(ITEM_FEATURES), list(BKT_FEATURES)).items():
            est = clone(m.estimator).fit(Xtr[cols].to_numpy(float), ytr)
            pr = est.predict_proba(Xva[cols].to_numpy(float))[:, 1]
            r, rt = compute_metrics(yva, pr), compute_metrics(yva[t], pr[t])
            folds.append({"model": name, "fold": k, **r, "auc_tail": rt["auc"], "n_features": len(cols)})
    cv = pd.DataFrame(folds)
    cv.to_csv(p["results_table"].parent / "ablation_cv_folds.csv", index=False)

    full = cv[cv["model"] == "All features"].set_index("fold")["auc"]
    rows = []
    for name, g in cv.groupby("model", sort=False):
        d = g.set_index("fold")["auc"] - full                   # paired by fold
        rows.append({"date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "phase": PHASE, "model": f"HistGB: {name}",
                     "dataset": "assistments2009", "protocol": "5fold_student_cv",
                     "auc_mean": g["auc"].mean(), "auc_std": g["auc"].std(ddof=1), "logloss_mean": g["logloss"].mean(),
                     "brier_mean": g["brier"].mean(), "acc_mean": g["acc"].mean(), "ece_mean": g["ece"].mean(),
                     "auc_tail_mean": g["auc_tail"].mean(),
                     "notes": f"{int(g['n_features'].iloc[0])} features; AUC vs all {d.mean():+.4f} (fold sd {d.std(ddof=1):.4f})"})
    append_results(rows, p["results_table"])
    print("\n=== ABLATION (HistGB, student-level 5-fold CV) ===")
    print(pd.DataFrame(rows)[["model", "auc_mean", "auc_std", "logloss_mean", "auc_tail_mean", "notes"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
