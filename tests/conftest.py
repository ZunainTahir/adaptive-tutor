import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df():
    """Small fake ASSISTments-style raw log (includes messy rows and multi-skill duplicates)."""
    rng = np.random.RandomState(0)
    rows, order = [], 1
    for user in range(1, 61):
        n = rng.randint(8, 40)
        for _ in range(n):
            problem = int(rng.randint(1, 50))
            skill = int(problem % 7) + 1
            correct = int(rng.rand() < 0.6)
            extra = dict(ms_first_response=int(rng.randint(500, 20000)),
                         attempt_count=int(rng.randint(1, 4)), hint_count=int(rng.randint(0, 3)))
            rows.append(dict(order_id=order, user_id=user, problem_id=problem, correct=correct,
                             skill_id=skill, skill_name=f"skill{skill}", **extra))
            if rng.rand() < 0.1:  # multi-skill duplicate: same order_id, another skill
                rows.append(dict(order_id=order, user_id=user, problem_id=problem, correct=correct,
                                 skill_id=skill + 10, skill_name=f"skill{skill + 10}", **extra))
            order += 1
    df = pd.DataFrame(rows)
    # inject mess
    df.loc[3, "skill_id"] = np.nan
    df.loc[5, "correct"] = 2
    df.loc[7, "user_id"] = np.nan
    return df


@pytest.fixture
def clean_df(raw_df):
    from tutor.data.cleaning import clean
    d, _ = clean(raw_df, min_interactions=10, multi_skill_rule="first")
    return d
