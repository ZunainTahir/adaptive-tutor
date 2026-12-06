"""Phase 2: build past-only features, run the five baselines with student-level 5-fold CV,
append the results to results/results_table.csv.

Run from the project root:  python scripts/run_baselines.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tutor.config import load_config
from tutor.data.splits import attach_folds
from tutor.evaluation.protocol import cross_validate, summarise
from tutor.evaluation.results import append_results
from tutor.features.build_features import build_user_features
from tutor.models.baselines import PFA, MajorityClass, PerProblemMean, PerSkillMean, PerStudentMean
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase2_baselines"


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    p, f = cfg["paths"], cfg["features"]

    df = pd.read_csv(p["clean_csv"])
    df = attach_folds(df, pd.read_csv(p["splits_csv"]))
    df = build_user_features(df, f["prior_correct"], f["m_user"], f["m_user_skill"])
    log.info("Features built: %d rows, %d columns", len(df), df.shape[1])

    models = {
        "Majority class": MajorityClass,
        "Per-student mean (past only)": PerStudentMean,
        "Per-skill mean": lambda: PerSkillMean(f["m_skill"]),
        "Per-problem mean": lambda: PerProblemMean(f["m_problem"], f["m_skill"]),
        "PFA (logistic)": PFA,
    }

    rows, folds = [], []
    for name, make in models.items():
        log.info("Cross-validating: %s", name)
        cv, _ = cross_validate(make, df, cfg["splits"]["tail_fraction"])
        rows.append(summarise(name, cv, PHASE))
        folds.append(cv.assign(model=name))

    pd.concat(folds).to_csv(p["results_table"].parent / "baselines_cv_folds.csv", index=False)
    table = append_results(rows, p["results_table"])

    show = pd.DataFrame(rows).set_index("model")[
        ["auc_mean", "auc_std", "logloss_mean", "brier_mean", "acc_mean", "ece_mean", "auc_tail_mean"]
    ].sort_values("auc_mean", ascending=False)
    print("\n=== BASELINES (student-level 5-fold CV) ===")
    print(show.round(4).to_string())
    log.info("Results table now has %d rows -> %s", len(table), p["results_table"])


if __name__ == "__main__":
    main()
