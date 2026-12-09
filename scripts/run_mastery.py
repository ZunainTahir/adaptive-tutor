"""Phase 4a: Bayesian Knowledge Tracing.

1. BKT alone, student-level 5-fold CV.
2. Gradient boosting with BKT mastery features added, same CV.
3. Save out-of-fold predictions and the BKT parameters fitted on all non-holdout students.

Run from the project root:  python scripts/run_mastery.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tutor.config import load_config
from tutor.data.splits import HOLDOUT, attach_folds
from tutor.evaluation.protocol import cross_validate, summarise
from tutor.evaluation.results import append_results
from tutor.features.build_features import build_user_features
from tutor.models.bkt import BKT
from tutor.models.supervised import bkt_boosting
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase4_mastery"


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    p, f, b = cfg["paths"], cfg["features"], cfg["bkt"]
    out = p["results_table"].parent

    df = pd.read_csv(p["clean_csv"])
    df = attach_folds(df, pd.read_csv(p["splits_csv"]))
    df = build_user_features(df, f["prior_correct"], f["m_user"], f["m_user_skill"])
    kw = dict(max_len=b["max_len"], n_iter=b["n_iter"], min_seqs=b["min_seqs"], seed=cfg["seed"])
    tail = cfg["splits"]["tail_fraction"]

    collected = []

    class CollectBKT(BKT):                                   # keeps the mastery values of every validation fold
        def predict(self, d):
            m = self.predict_mastery(d)
            collected.append(m)
            return m["bkt_pcorrect"].to_numpy()

    log.info("Cross-validating BKT alone")
    cv_b, oof_b = cross_validate(lambda: CollectBKT(**kw), df, tail)
    mastery = pd.concat(collected).reindex(df.index)["bkt_mastery"]
    log.info("   AUC %.4f +/- %.4f", cv_b["auc"].mean(), cv_b["auc"].std(ddof=1))

    log.info("Cross-validating HistGB + BKT mastery features (slow: BKT is refitted out-of-fold)")
    cv_h, oof_h = cross_validate(bkt_boosting(cfg), df, tail)
    log.info("   AUC %.4f +/- %.4f", cv_h["auc"].mean(), cv_h["auc"].std(ddof=1))

    rows = [summarise("BKT (per-skill)", cv_b, PHASE, notes="4 parameters per skill, EM"),
            summarise("HistGB + BKT mastery features", cv_h, PHASE, notes="user+item+BKT features")]
    pd.concat([cv_b.assign(model="BKT (per-skill)"), cv_h.assign(model="HistGB + BKT mastery features")]) \
        .to_csv(out / "mastery_cv_folds.csv", index=False)
    table = append_results(rows, p["results_table"])

    keep = df["fold"] != HOLDOUT
    df.assign(bkt_pred=oof_b, bkt_mastery=mastery, hgb_bkt_pred=oof_h)[keep][
        ["user_id", "seq_idx", "skill_id", "problem_id", "fold", "u_n", "us_n", "correct",
         "bkt_pred", "bkt_mastery", "hgb_bkt_pred"]].to_csv(out / "oof_mastery.csv", index=False)

    final = BKT(**kw).fit(df[keep])
    final.save(out / "bkt_params.csv")
    log.info("Saved BKT parameters for %d skills -> %s", len(final.params), out / "bkt_params.csv")

    ctx = table[table["phase"].isin(["phase2_baselines", "phase3_models", PHASE])] \
        .sort_values("auc_mean", ascending=False).head(8)
    print("\n=== TOP MODELS SO FAR (student-level 5-fold CV) ===")
    print(ctx[["phase", "model", "auc_mean", "auc_std", "logloss_mean", "brier_mean", "ece_mean",
               "auc_tail_mean"]].round(4).to_string(index=False))
    print("\n=== BKT PARAMETERS (median over fitted skills) ===")
    print(final.params[final.params["fitted"]][["L0", "T", "S", "G"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
