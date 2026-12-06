from tutor.data.cleaning import clean


def test_no_missing_and_binary_target(clean_df):
    assert clean_df[["user_id", "problem_id", "skill_id", "correct"]].notna().all().all()
    assert set(clean_df["correct"].unique()) <= {0, 1}


def test_multi_skill_first_keeps_one_row_per_order(clean_df):
    assert clean_df["order_id"].is_unique


def test_explode_keeps_more_rows(raw_df):
    first, _ = clean(raw_df, 10, "first")
    explode, _ = clean(raw_df, 10, "explode")
    assert len(explode) > len(first)


def test_min_interactions(clean_df):
    assert clean_df.groupby("user_id").size().min() >= 10


def test_history_is_time_sorted(clean_df):
    for _, g in clean_df.groupby("user_id"):
        assert g["order_id"].is_monotonic_increasing
        assert list(g["seq_idx"]) == list(range(len(g)))
