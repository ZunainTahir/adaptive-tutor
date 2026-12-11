"""Phase 5b: teaching policies in a simulated classroom.

Students follow BKT dynamics with the parameters learned in Phase 4 (results/bkt_params.csv), plus per-student speed
differences and prerequisites. Policies see only answers (a BKT belief), except the oracle.
Q-learning is trained on the base scenario, then every policy is tested on unseen simulated students in all
scenarios (forgetting, noisy answers, slow learners). A second Q-learner is trained on all scenarios.

Run from the project root (after run_mastery.py):  python scripts/run_simulation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tutor.config import load_config
from tutor.evaluation.results import append_results
from tutor.policy.evaluate import paired_ci, run, summarise
from tutor.policy.heuristics import STRATEGIES, Heuristic, Oracle
from tutor.policy.q_learning import QPolicy
from tutor.simulator.student_sim import skill_table
from tutor.utils import get_logger, set_seed

log = get_logger()
PHASE = "phase5_policy"


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    pc = cfg["policy"]
    out = cfg["paths"]["results_table"].parent
    params = out / "bkt_params.csv"
    if not params.exists():
        raise SystemExit("results/bkt_params.csv not found. Run scripts/run_mastery.py first.")
    table, prereq = skill_table(params, pc["n_skills"], cfg["seed"])
    log.info("Simulating %d skills; prerequisites: %s", len(table), prereq.tolist())
    scen = pc["scenarios"]

    log.info("Training Q-learning on the base scenario only")
    q_base = QPolicy(len(table), name="Q-learning (trained on base)")
    hist_b = q_base.train(table, prereq, [scen["base"]], pc, seed=cfg["seed"], log=log)
    log.info("Training Q-learning on all scenarios")
    q_all = QPolicy(len(table), name="Q-learning (trained on all scenarios)")
    hist_a = q_all.train(table, prereq, list(scen.values()), pc, seed=cfg["seed"] + 1, log=log)
    pd.DataFrame({"episode": range(len(hist_b)), "base_only": hist_b, "all_scenarios": hist_a}) \
        .to_csv(out / "policy_training_curve.csv", index=False)
    q_base.policy_table().to_csv(out / "policy_q_table_base.csv", index=False)

    policies = [Heuristic("random"), Heuristic("round_robin")] + [Heuristic(s) for s in STRATEGIES
                                                                  if s != "round_robin"] + [Heuristic("weakest", pc["teacher_forget"]), Heuristic("spaced", pc["teacher_forget"]),
                                                                  q_base, q_all, Oracle()]
    rows, per_student = [], {}
    for sname, sc in scen.items():
        results = {}
        for pol in policies:
            res = run(pol, table, prereq, sc, pc, pc["n_eval_students"], seed=777 + len(sname))
            results[pol.name] = res
        best_h = max((k for k in results if k.startswith("Heuristic") and "random" not in k),
                     key=lambda k: results[k]["mastery"].mean())
        for name, res in results.items():
            s = summarise(res, pc["horizon"], pc["n_boot"])
            d, lo, hi = paired_ci(res["mastery"], results[best_h]["mastery"], pc["n_boot"])
            rows.append({"date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "phase": PHASE, "model": name,
                         "dataset": f"simulator:{sname}",
                         "protocol": f"{pc['n_eval_students']}_students_{pc['horizon']}_questions",
                         **s, "gain_vs_best_heuristic": d, "gain_lo": lo, "gain_hi": hi,
                         "notes": f"best heuristic here: {best_h}"})
            per_student[(sname, name)] = res["mastery"]
    append_results(rows, cfg["paths"]["results_table"])
    res_df = pd.DataFrame(rows).drop(columns=["date"])
    res_df.to_csv(out / "policy_results.csv", index=False)

    print("\n=== TEACHING POLICIES: final share of skills truly mastered (higher is better) ===")
    piv = res_df.pivot(index="model", columns="dataset", values="mastery_mean").round(3)
    print(piv.sort_values("simulator:base", ascending=False).to_string())
    print("\n=== BASE SCENARIO DETAIL ===")
    b = res_df[res_df["dataset"] == "simulator:base"].sort_values("mastery_mean", ascending=False)
    print(b[["model", "mastery_mean", "mastery_lo", "mastery_hi", "reach80_share", "steps_to_80_median",
             "wasted_share", "gain_vs_best_heuristic", "gain_lo", "gain_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
