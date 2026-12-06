from pathlib import Path

import pandas as pd

REQUIRED_COLS = ["order_id", "user_id", "problem_id", "correct", "skill_id"]

# Extra columns kept when present (used later for features).
OPTIONAL_COLS = [
    "skill_name", "attempt_count", "ms_first_response", "hint_count", "hint_total",
    "first_action", "opportunity", "opportunity_original", "original", "answer_type",
    "tutor_mode", "assignment_id", "assistment_id", "sequence_id", "student_class_id",
    "teacher_id", "school_id", "template_id", "overlap_time",
]


def load_raw(path, encodings=("utf-8", "latin-1")) -> pd.DataFrame:
    """Read the raw ASSISTments CSV, trying several encodings, and check required columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Put the ASSISTments skill builder CSV there "
            f"(and rename it to {path.name} or change paths.raw_csv in configs/config.yaml)."
        )
    last_err = None
    df = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError as e:
            last_err = e
    if df is None:
        raise last_err

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Columns found: {list(df.columns)}")

    keep = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in df.columns]
    return df[keep].copy()
