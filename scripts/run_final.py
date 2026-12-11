"""Phase 6b: FINAL evaluation on the untouched holdout students. Run once, after every design decision is made.

Every model is trained on all non-holdout students and scored on the holdout students. Confidence intervals come from
a student-level bootstrap. Also reports paired AUC differences between key model pairs.

Run from the project root:  python scripts/run_final.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tutor.config import load_config
from tutor.data.splits import HOLDOUT, attach_folds, tail_mask
from tutor.evaluation.bootstrap import bootstrap_auc, paired_auc_diff
from tutor.evaluation.metrics import compute_metrics
from tutor.evaluation.results import append_results
from tutor.features.build_features import build_user_features
from tutor.models.baselines import PFA, PerProblemMean, PerSkillMean, PerStudentMean
from tutor.models.bkt import BKT
from tutor.models.supervised import bkt_boosting, model_zoo
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase6_final"


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    done = cfg["paths"]["results_table"].parent / "final_holdout_results.csv"
    if done.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{done.name} already exists: the holdout was already used. Re-running to tune anything "
                         "would invalidate it. Use --force only to reproduce the same run.")
    p, f, b = cfg["paths"], cfg["features"], cfg["bkt"]
    df = attach_folds(pd.read_csv(p["clean_csv"]), pd.read_csv(p["splits_csv"]))
    df = build_user_features(df, f["prior_correct"], f["m_user"], f["m_user_skill"])
    hold = (df["fold"] == HOLDOUT).to_numpy()
    train, test = df[~hold], df[hold]
    tail = tail_mask(df, cfg["splits"]["tail_fraction"]).to_numpy()[hold]
    log.info("Train: %d students / %d rows.  HOLDOUT: %d students / %d rows", train["user_id"].nunique(), len(train),
             test["user_id"].nunique(), len(test))
    y, users = test["correct"].to_numpy(), test["user_id"].to_numpy()

    kw = dict(max_len=b["max_len"], n_iter=b["n_iter"], min_seqs=b["min_seqs"], seed=cfg["seed"])
    zoo = model_zoo(cfg)
    models = {
        "Per-skill mean": lambda: PerSkillMean(f["m_skill"]),
        "Per-problem mean": lambda: PerProblemMean(f["m_problem"], f["m_skill"]),
        "PFA (logistic)": PFA,
        "BKT (per-skill)": lambda: BKT(**kw),
        "Logistic regression": zoo["Logistic regression"],
        "Random forest": zoo["Random forest"],
        "Gradient boosting (HistGB)": zoo["Gradient boosting (HistGB)"],
        "HistGB + BKT mastery features": bkt_boosting(cfg),
    }
    preds, rows = {}, []
    for name, make in models.items():
        log.info("Fitting on all non-holdout students: %s", name)
        pr = np.asarray(make().fit(train).predict(test), float)
        preds[name] = pr
        auc, lo, hi = bootstrap_auc(y, pr, users, cfg["final"]["n_boot"], cfg["seed"])
        m, mt = compute_metrics(y, pr), compute_metrics(y[tail], pr[tail])
        log.info("   AUC %.4f [%.4f, %.4f]", auc, lo, hi)
        rows.append({"date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "phase": PHASE, "model": name,
                     "dataset": "assistments2009_holdout", "protocol": "holdout_students",
                     "auc_mean": auc, "auc_lo": lo, "auc_hi": hi, "logloss_mean": m["logloss"],
                     "brier_mean": m["brier"], "acc_mean": m["acc"], "ece_mean": m["ece"],
                     "auc_tail_mean": mt["auc"], "notes": f"{test['user_id'].nunique()} unseen students"})
    append_results(rows, p["results_table"])
    res = pd.DataFrame(rows).drop(columns=["date"])
    out = p["results_table"].parent
    res.to_csv(out / "final_holdout_results.csv", index=False)

    pairs = [("HistGB + BKT mastery features", "Gradient boosting (HistGB)"),
             ("HistGB + BKT mastery features", "PFA (logistic)"),
             ("HistGB + BKT mastery features", "BKT (per-skill)"),
             ("Gradient boosting (HistGB)", "PFA (logistic)"),
             ("BKT (per-skill)", "PFA (logistic)")]
    pr_rows = []
    for a, c in pairs:
        d, lo, hi = paired_auc_diff(y, preds[a], preds[c], users, cfg["final"]["n_boot"], cfg["seed"])
        pr_rows.append({"model_a": a, "model_b": c, "auc_diff": d, "lo": lo, "hi": hi,
                        "significant": bool(lo > 0 or hi < 0)})
    pd.DataFrame(pr_rows).to_csv(out / "final_paired_differences.csv", index=False)
    pd.DataFrame({"user_id": users, "seq_idx": test["seq_idx"].to_numpy(), "correct": y,
                  **{k: v for k, v in preds.items()}}).to_csv(out / "final_holdout_predictions.csv", index=False)

    print("\n=== FINAL HOLDOUT RESULTS (unseen students, 95% student-bootstrap CI) ===")
    print(res[["model", "auc_mean", "auc_lo", "auc_hi", "logloss_mean", "brier_mean", "ece_mean", "auc_tail_mean"]]
          .round(4).to_string(index=False))
    print("\n=== PAIRED AUC DIFFERENCES (a - b) ===")
    print(pd.DataFrame(pr_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
