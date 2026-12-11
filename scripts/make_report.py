"""Phase 6c: assemble reports/final_report.md (and .docx if python-docx is installed) from the saved results.
Every number in the text comes from results/*.csv|json; nothing is typed by hand. Re-run after any experiment.

Run from the project root:  python scripts/make_report.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tutor.config import ROOT, load_config
from tutor.reporting import Report
from tutor.utils import get_logger

log = get_logger()


def read(path, default=None):
    return pd.read_csv(path) if path.exists() else default


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    cfg = load_config()
    p = cfg["paths"]
    res = p["results_table"].parent
    fig_dir = p["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    T = read(p["results_table"])
    audit = json.loads(p["audit_report"].read_text()) if p["audit_report"].exists() else {}
    final = read(res / "final_holdout_results.csv")
    paired = read(res / "final_paired_differences.csv")
    abl = T[T["phase"] == "phase6_ablation"] if T is not None else None
    rec = read(res / "recommender_results.csv")
    pol = read(res / "policy_results.csv")
    prof = read(res / "cluster_profiles.csv")
    csum = json.loads((res / "cluster_summary.json").read_text()) if (res / "cluster_summary.json").exists() else {}

    R = Report("Adaptive Tutor: knowledge tracing, recommendation and teaching policies",
               "AIML end-semester project, GIKI. Generated from results/ by scripts/make_report.py")

    R.h("1. Problem and data")
    R.p("An adaptive tutor should estimate what a student knows, predict what they will get right, recommend what to "
        "practise next, and choose a teaching strategy. This project builds each part and evaluates it honestly on "
        "the ASSISTments 2009-2010 skill-builder log.")
    if audit:
        R.bullets([f"{audit.get('final_students', 'n/a')} students, {audit.get('final_rows', 'n/a')} interactions, "
                   f"{audit.get('final_skills', 'n/a')} skills, {audit.get('final_problems', 'n/a')} problems after cleaning "
                   f"(from {audit.get('raw_rows', 'n/a')} raw rows).",
                   f"Overall accuracy {fmt(audit.get('overall_accuracy', float('nan')))}.",
                   "Splits are by student: five cross-validation folds plus a holdout of unseen students that was "
                   "used once, for the final evaluation. Features use only earlier interactions."])

    R.h("2. Predicting the next answer")
    R.p("Models are compared with student-level 5-fold cross-validation (AUC, log-loss, Brier score, expected "
        "calibration error, and AUC on the last 20% of each history).")
    if T is not None:
        cv = T[T["phase"].isin(["phase2_baselines", "phase3_models", "phase4_mastery"])]
        cv = cv.sort_values("auc_mean", ascending=False)[["phase", "model", "auc_mean", "auc_std", "logloss_mean",
                                                          "ece_mean", "auc_tail_mean"]].round(4)
        R.table(cv, "Cross-validation results (development students)")
    if final is not None:
        R.h("2.1 Final evaluation on unseen students", 2)
        R.table(final[["model", "auc_mean", "auc_lo", "auc_hi", "logloss_mean", "brier_mean", "ece_mean",
                       "auc_tail_mean"]].round(4), "Holdout students, 95% student-level bootstrap interval for AUC")
        if paired is not None:
            R.table(paired.round(4), "Paired AUC differences (a minus b) with 95% intervals")
            sig = paired[paired["significant"]]
            R.p(f"{len(sig)} of {len(paired)} compared pairs differ with an interval that excludes zero. "
                "Pairs whose interval includes zero should be reported as 'no evidence of a difference'.")
        best = final.sort_values("auc_mean", ascending=False).iloc[0]
        R.p(f"The highest holdout AUC is {best['model']} at {fmt(best['auc_mean'], 4)} "
            f"(95% interval {fmt(best['auc_lo'], 4)} to {fmt(best['auc_hi'], 4)}).")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        d = final.sort_values("auc_mean")
        ax.errorbar(d["auc_mean"], range(len(d)), xerr=[d["auc_mean"] - d["auc_lo"], d["auc_hi"] - d["auc_mean"]],
                    fmt="o", color="#2F5D8A", capsize=3)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels(d["model"])
        ax.set_xlabel("AUC on unseen students (95% CI)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(fig_dir / "final_auc.png", dpi=160)
        plt.close()
        R.image(fig_dir / "final_auc.png", "Final holdout AUC with intervals")
    if abl is not None and len(abl):
        R.h("2.2 Ablation", 2)
        R.table(abl[["model", "auc_mean", "auc_std", "logloss_mean", "auc_tail_mean", "notes"]].round(4),
                "Gradient boosting on feature subsets (5-fold CV)")

    R.h("3. Learner segments")
    if prof is not None:
        R.p(f"K-means with k = {csum.get('k', 'n/a')} on {csum.get('pca_components', 'n/a')} PCA components; "
            f"restart stability (ARI) {fmt(csum.get('kmeans_stability_ari', float('nan')))}. Agreement with "
            f"hierarchical and Gaussian-mixture clustering is lower (ARI {fmt(csum.get('ari_kmeans_vs_hier', float('nan')), 2)} "
            f"and {fmt(csum.get('ari_kmeans_vs_gmm', float('nan')), 2)}), so the segments are soft groupings along a "
            "spectrum rather than sharply separated groups.")
        R.table(prof.round(3), "Segment profiles")

    R.h("4. Recommender")
    if rec is not None:
        R.p("Each student's problems were split 80/20. Models predict success on the held-out 20% and rank them by "
            "predicted weakness (precision@10 of problems the student really got wrong).")
        R.table(rec[["model", "auc_mean", "rmse_mean", "weak_precision_at_n", "notes"]].round(4),
                "Recommender results (single split, no intervals)")

    R.h("5. Teaching policies in simulation")
    if pol is not None:
        R.p("Simulated students follow BKT dynamics with parameters learned from the real data, plus per-student "
            "speed differences and prerequisites. The tutor sees only answers. The oracle sees the hidden state and "
            "is an upper bound. Results are for the simulator, not for real students.")
        piv = pol.pivot(index="model", columns="dataset", values="mastery_mean").sort_values("simulator:base",
                                                                                           ascending=False)
        R.table(piv.round(3).reset_index(), "Share of skills truly mastered after the session")
        b = pol[(pol["dataset"] == "simulator:base") & pol["model"].str.startswith("Q-learning")]
        for _, r in b.iterrows():
            R.p(f"{r['model']}: paired gain over the best heuristic {fmt(r['gain_vs_best_heuristic'], 3)} "
                f"(95% interval {fmt(r['gain_lo'], 3)} to {fmt(r['gain_hi'], 3)}).")

    R.h("6. Limitations")
    R.bullets([
        "One dataset, one school year; results may not transfer to other systems or subjects.",
        "Skill labels and problem order come from the log; the skill-builder design (practise until 3 correct in a row) "
        "makes early attempts more informative than late ones.",
        "The simulator is built from the same BKT model the tutor uses, so it favours BKT-style tutors and says nothing "
        "about real learning gains. A classroom trial would be needed.",
        "Recommender results use a single random split.",
        "Clustering silhouette is low; segments are descriptive, not definitive.",
        "Hyper-parameters were set to sensible defaults, not tuned extensively.",
    ])

    R.h("7. Growth path")
    R.bullets(["Deep learning: replace BKT with deep knowledge tracing (LSTM / attention) and compare under the same protocol.",
               "NLP and vision: read problem text for difficulty and skill; handle handwritten or diagram answers.",
               "LLMs: generate hints and explanations, grounded in the tutor's belief state.",
               "Agentic AI: an agent that plans a multi-session study path using the knowledge-tracing and policy modules."])

    R.h("References")
    R.bullets(["Corbett, A. T. and Anderson, J. R. (1995). Knowledge tracing: modeling the acquisition of procedural knowledge. User Modeling and User-Adapted Interaction, 4.",
               "Pavlik, P. I., Cen, H. and Koedinger, K. R. (2009). Performance Factors Analysis: a new alternative to knowledge tracing. AIED.",
               "Piech, C. et al. (2015). Deep knowledge tracing. NeurIPS.",
               "Koren, Y., Bell, R. and Volinsky, C. (2009). Matrix factorization techniques for recommender systems. IEEE Computer, 42(8).",
               "Feng, M., Heffernan, N. and Koedinger, K. (2009). Addressing the assessment challenge with an online system that tutors as it assesses. User Modeling and User-Adapted Interaction, 19.",
               "Check these entries against the format your instructor requires before submission."])

    out = ROOT / "reports"
    R.save_markdown(out / "final_report.md")
    ok = R.save_docx(out / "final_report.docx")
    log.info("Wrote %s%s", out / "final_report.md", " and final_report.docx" if ok else
             " (install python-docx to also get a Word file)")


if __name__ == "__main__":
    main()
