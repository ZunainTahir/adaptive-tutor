"""Phase 5a: recommenders. Which problems should a student practise next?

Task: hold out 20% of every student's problems; predict whether the student gets each one right (AUC, RMSE) and
rank held-out problems by predicted weakness (precision@10 of really-wrong problems). Students are shared between
train and test here (the recommender knows the student), problems are not.

Run from the project root:  python scripts/run_recommender.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tutor.config import load_config
from tutor.data.splits import HOLDOUT, attach_folds
from tutor.evaluation.results import append_results
from tutor.recommender.collaborative import UserKNN
from tutor.recommender.common import evaluate, first_attempts, split_per_student
from tutor.recommender.content_based import ContentBased, Popularity
from tutor.recommender.latent_factor import ALS
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase5_recommender"


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    p, r, f = cfg["paths"], cfg["recommender"], cfg["features"]
    out = p["results_table"].parent

    df = attach_folds(pd.read_csv(p["clean_csv"]), pd.read_csv(p["splits_csv"]))
    df = df[df["fold"] != HOLDOUT]                               # holdout students stay untouched
    d = first_attempts(df, r["min_problems"], r["max_users"], cfg["seed"])
    train, test = split_per_student(d, r["test_fraction"], cfg["seed"])
    log.info("%d students, %d problems, train %d / test %d first attempts", d["u"].nunique(), d["i"].nunique(),
             len(train), len(test))

    models = [Popularity(f["prior_correct"], f["m_problem"]),
              ContentBased(f["prior_correct"], f["m_problem"], f["m_user_skill"]),
              UserKNN(r["knn_k"], f["prior_correct"], f["m_problem"]),
              ALS(r["als_factors"], r["als_reg"], r["als_iters"], cfg["seed"])]
    rows, scores = [], {}
    for m in models:
        log.info("Fitting %s", m.name)
        s = m.fit(train).predict(test)
        scores[m.name] = s
        res = evaluate(test, s, r["top_n"])
        log.info("   AUC %.4f  RMSE %.4f  weak-precision@%d %.3f (base %.3f)", res["auc"], res["rmse"],
                 r["top_n"], res[f"weak_precision@{r['top_n']}"], res["weak_base_rate"])
        rows.append({"date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "phase": PHASE, "model": m.name,
                     "dataset": "assistments2009", "protocol": "per_student_20pct_problem_holdout",
                     "auc_mean": res["auc"], "rmse_mean": res["rmse"],
                     "weak_precision_at_n": res[f"weak_precision@{r['top_n']}"],
                     "notes": f"base rate of wrong answers {res['weak_base_rate']:.3f}"})
    append_results(rows, p["results_table"])
    pd.DataFrame(rows).drop(columns=["date"]).to_csv(out / "recommender_results.csv", index=False)
    test.assign(**{k: v for k, v in scores.items()}).to_csv(out / "recommender_test_scores.csv", index=False)

    print("\n=== RECOMMENDER RESULTS (per-student 20% problem holdout) ===")
    print(pd.DataFrame(rows)[["model", "auc_mean", "rmse_mean", "weak_precision_at_n", "notes"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
