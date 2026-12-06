import pandas as pd


def clean(df: pd.DataFrame, min_interactions: int = 10, multi_skill_rule: str = "first"):
    """Clean the raw log. Returns (clean_df, report) where report counts rows after each step.

    Steps:
      1. drop rows missing user, problem, correctness or skill
      2. keep only correct in {0, 1}
      3. handle multi-skill duplicates (same order_id repeated once per skill)
      4. sort each student's history by time (order_id)
      5. drop students with too few interactions
      6. add index columns: seq_idx (position in student's history), user_idx, skill_idx
    """
    if multi_skill_rule not in {"first", "explode"}:
        raise ValueError("multi_skill_rule must be 'first' or 'explode'")

    report = {"raw_rows": int(len(df)), "raw_students": int(df["user_id"].nunique())}
    d = df.copy()

    d = d.dropna(subset=["user_id", "problem_id", "correct", "skill_id", "order_id"])
    report["after_drop_missing"] = int(len(d))

    d["correct"] = pd.to_numeric(d["correct"], errors="coerce")
    d = d[d["correct"].isin([0, 1])]
    d["correct"] = d["correct"].astype(int)
    report["after_binary_correct"] = int(len(d))

    d = d.drop_duplicates()
    if multi_skill_rule == "first":
        d = d.sort_values(["order_id"], kind="stable").drop_duplicates(subset=["order_id"], keep="first")
    else:
        d = d.drop_duplicates(subset=["order_id", "skill_id"], keep="first")
    report["after_dedupe"] = int(len(d))

    for c in ["order_id", "user_id", "problem_id", "skill_id"]:
        d[c] = d[c].astype(int)

    d = d.sort_values(["user_id", "order_id"], kind="stable").reset_index(drop=True)

    counts = d.groupby("user_id")["order_id"].transform("size")
    d = d[counts >= min_interactions].reset_index(drop=True)
    report["after_min_interactions"] = int(len(d))

    d["seq_idx"] = d.groupby("user_id").cumcount()
    d["user_idx"] = pd.factorize(d["user_id"])[0]
    d["skill_idx"] = pd.factorize(d["skill_id"])[0]

    report.update({
        "final_rows": int(len(d)),
        "final_students": int(d["user_id"].nunique()),
        "final_skills": int(d["skill_id"].nunique()),
        "final_problems": int(d["problem_id"].nunique()),
        "overall_accuracy": float(d["correct"].mean()) if len(d) else float("nan"),
        "max_history_length": int(d.groupby("user_id").size().max()) if len(d) else 0,
    })
    return d, report
