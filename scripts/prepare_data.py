"""Phase 1 pipeline: raw CSV -> clean CSV -> student-level splits.

Run from the project root:  python scripts/prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e .

from tutor.config import load_config
from tutor.data.cleaning import clean
from tutor.data.loader import load_raw
from tutor.data.splits import assign_student_splits, attach_folds, holdout_mask, tail_mask
from tutor.utils import get_logger, save_json, set_seed

log = get_logger()


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    p = cfg["paths"]

    log.info("Loading %s", p["raw_csv"])
    raw = load_raw(p["raw_csv"], cfg["data"]["encodings"])
    log.info("Raw: %d rows, columns: %s", len(raw), list(raw.columns))

    df, report = clean(raw, cfg["data"]["min_interactions_per_student"], cfg["data"]["multi_skill_rule"])
    p["clean_csv"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p["clean_csv"], index=False)
    log.info("Saved clean data -> %s", p["clean_csv"])

    s = cfg["splits"]
    assignment = assign_student_splits(df, s["n_folds"], s["holdout_fraction"], cfg["seed"])
    p["splits_csv"].parent.mkdir(parents=True, exist_ok=True)
    assignment.to_csv(p["splits_csv"], index=False)
    log.info("Saved splits -> %s", p["splits_csv"])

    full = attach_folds(df, assignment)
    report["students_per_fold"] = {str(k): int(v) for k, v in assignment["fold"].value_counts().sort_index().items()}
    report["holdout_rows"] = int(holdout_mask(full).sum())
    report["tail_rows"] = int(tail_mask(df, s["tail_fraction"]).sum())
    save_json(report, p["audit_report"])

    print("\n=== DATA AUDIT REPORT ===")
    for k, v in report.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
