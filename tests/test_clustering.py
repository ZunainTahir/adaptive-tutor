import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from tutor.models.clustering import (choose_k, fit_all, kmeans_stability, prepare, profiles, select_k,
                                     student_features)


def test_student_features_one_row_per_student(clean_df):
    f = student_features(clean_df)
    assert len(f) == clean_df["user_id"].nunique()
    assert not f.isna().any().any()
    assert {"log_n", "accuracy", "improvement", "mean_logt", "hint_rate"} <= set(f.columns)


def blobs(seed=0):
    rng = np.random.RandomState(seed)
    centers = np.array([[0, 0, 0], [6, 6, 0], [0, 6, 6]])
    X = np.vstack([c + rng.randn(150, 3) * 0.6 for c in centers])
    return pd.DataFrame(X, columns=["a", "b", "c"]), np.repeat([0, 1, 2], 150)


def test_algorithms_recover_obvious_clusters():
    f, truth = blobs()
    _, X, _ = prepare(f)
    for name, lab in fit_all(X, 3).items():
        assert adjusted_rand_score(truth, lab) > 0.95, name
    assert kmeans_stability(X, 3, 5) > 0.95


def test_model_selection_prefers_true_k():
    f, _ = blobs()
    _, X, _ = prepare(f)
    sel = select_k(X, 2, 5)
    assert choose_k(sel, 2, 5) == 3
    assert sel.loc[sel["k"] == 3, "gmm_bic"].iloc[0] == sel["gmm_bic"].min()


def test_outliers_do_not_form_their_own_cluster():
    f, truth = blobs()
    out = pd.DataFrame([[400.0, -300.0, 500.0], [450.0, -320.0, 480.0]], columns=f.columns)
    both = pd.concat([f, out], ignore_index=True)
    _, X, _ = prepare(both)
    lab = fit_all(X, 3)["kmeans"]
    assert adjusted_rand_score(truth, lab[:len(f)]) > 0.9
    sel = select_k(X, 2, 5)
    assert choose_k(sel, 2, 5) == 3 and sel.loc[sel["k"] == 3, "kmeans_min_share"].iloc[0] > 0.2


def test_choose_k_skips_tiny_clusters():
    import pandas as pd
    sel = pd.DataFrame({"k": [3, 4, 5], "kmeans_silhouette": [0.25, 0.27, 0.30], "kmeans_min_share": [0.2, 0.15, 0.001]})
    assert choose_k(sel, 3, 5) == 4


def test_profiles_sizes_add_up():
    f, truth = blobs()
    p = profiles(f, truth)
    assert p["students"].sum() == len(f) and np.isclose(p["share"].sum(), 1)
