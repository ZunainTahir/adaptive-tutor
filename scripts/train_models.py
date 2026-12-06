"""Phase 3: compare classical models with student-level 5-fold CV, then explain the best one.

Run from the project root:
    python scripts/train_models.py                       # all models except the slow RBF SVM
    python scripts/train_models.py --with-rbf            # also the RBF SVM (about 10 minutes more)
    python scripts/train_models.py --only forest tree    # only models whose name contains these words
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tutor.config import load_config
from tutor.data.splits import HOLDOUT, attach_folds
from tutor.evaluation.importance import permutation_importance
from tutor.evaluation.protocol import cross_validate, summarise
from tutor.evaluation.results import append_results
from tutor.features.build_features import build_user_features
from tutor.models.supervised import model_zoo
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase3_models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rbf", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    p, f = cfg["paths"], cfg["features"]
    out = p["results_table"].parent

    df = pd.read_csv(p["clean_csv"])
    df = attach_folds(df, pd.read_csv(p["splits_csv"]))
    df = build_user_features(df, f["prior_correct"], f["m_user"], f["m_user_skill"])

    zoo = model_zoo(cfg, with_rbf=args.with_rbf)
    if args.only:
        zoo = {k: v for k, v in zoo.items() if any(w.lower() in k.lower() for w in args.only)}

    rows, folds, oofs = [], [], {}
    for name, make in zoo.items():
        log.info("Cross-validating: %s", name)
        cv, oof = cross_validate(make, df, cfg["splits"]["tail_fraction"])
        log.info("   AUC %.4f +/- %.4f", cv["auc"].mean(), cv["auc"].std(ddof=1))
        rows.append(summarise(name, cv, PHASE, notes="user+item features"))
        folds.append(cv.assign(model=name))
        oofs[name] = oof

    pd.concat(folds).to_csv(out / "models_cv_folds.csv", index=False)
    table = append_results(rows, p["results_table"])

    best = max(rows, key=lambda r: r["auc_mean"])["model"]
    log.info("Best model this run: %s", best)
    o = df.assign(pred=oofs[best])[df["fold"] != HOLDOUT]
    o[["user_id", "seq_idx", "skill_id", "problem_id", "fold", "u_n", "correct", "pred"]].assign(model=best) \
        .to_csv(out / "oof_best_model.csv", index=False)

    log.info("Permutation importance for %s (fold 0 as validation)", best)
    mask = df["fold"] != HOLDOUT
    fm = zoo[best]().fit(df[mask & (df["fold"] != 0)])
    base, imp = permutation_importance(fm, df[df["fold"] == 0], seed=cfg["seed"])
    imp.assign(model=best, base_auc=base).to_csv(out / "feature_importance.csv", index=False)

    ctx = table[table["phase"].isin(["phase2_baselines", PHASE])].sort_values("auc_mean", ascending=False)
    print("\n=== ALL MODELS SO FAR (student-level 5-fold CV) ===")
    print(ctx[["phase", "model", "auc_mean", "auc_std", "logloss_mean", "brier_mean", "acc_mean", "ece_mean",
               "auc_tail_mean"]].round(4).to_string(index=False))
    print(f"\n=== TOP FEATURES for {best} (AUC drop when shuffled) ===")
    print(imp.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
