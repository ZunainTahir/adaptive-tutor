"""Phase 3 models: classical ML (plus one small neural net) on past-only + item-difficulty features.

Every model is wrapped in FeatureModel so that:
  * item difficulty for TRAINING rows is computed out-of-fold by student (no label memorisation)
  * item difficulty for VALIDATION rows comes from stats fitted on training students only
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from tutor.features.build_features import (ITEM_FEATURES, apply_item_stats, fit_item_stats, oof_item_features,
                                           user_feature_cols)


class FeatureModel:
    def __init__(self, name, estimator, scale=False, prior=0.66, m_problem=10, m_skill=20,
                 oof_splits=5, seed=42, max_train=None):
        self.name, self.estimator, self.scale = name, estimator, scale
        self.prior, self.m_problem, self.m_skill = prior, m_problem, m_skill
        self.oof_splits, self.seed, self.max_train = oof_splits, seed, max_train

    @property
    def names(self):
        return self.cols + ITEM_FEATURES

    def _matrix(self, df, item):
        return pd.concat([df[self.cols], item[ITEM_FEATURES]], axis=1).to_numpy(dtype=float)

    def matrix(self, df):
        """Model input for rows of df, using item stats fitted on the training students."""
        return self._matrix(df, apply_item_stats(df, self.stats))

    def predict_matrix(self, X):
        if self.scale:
            X = self.scaler.transform(X)
        return self.est.predict_proba(X)[:, 1]

    def fit(self, train):
        self.cols = user_feature_cols(train)
        item = oof_item_features(train, self.prior, self.m_problem, self.m_skill, self.oof_splits, self.seed)
        X, y = self._matrix(train, item), train["correct"].to_numpy()
        if self.max_train and len(X) > self.max_train:
            idx = np.random.RandomState(self.seed).choice(len(X), self.max_train, replace=False)
            X, y = X[idx], y[idx]
        if self.scale:
            self.scaler = StandardScaler().fit(X)
            X = self.scaler.transform(X)
        self.est = clone(self.estimator).fit(X, y)
        self.stats = fit_item_stats(train, self.prior, self.m_problem, self.m_skill)
        return self

    def predict(self, df):
        return self.predict_matrix(self.matrix(df))


def model_zoo(cfg, with_rbf=False):
    """name -> factory. Hyperparameters are sensible defaults; tuning comes later."""
    f, seed = cfg["features"], cfg["seed"]

    def wrap(name, est, **kw):
        return lambda: FeatureModel(name, est, prior=f["prior_correct"], m_problem=f["m_problem"],
                                    m_skill=f["m_skill"], oof_splits=f["item_oof_splits"], seed=seed, **kw)

    zoo = {
        "Logistic regression": wrap("Logistic regression", LogisticRegression(max_iter=500), scale=True),
        "Decision tree": wrap("Decision tree", DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=100, random_state=seed)),
        "Random forest": wrap("Random forest", RandomForestClassifier(
            n_estimators=150, min_samples_leaf=30, max_features="sqrt", n_jobs=-1, random_state=seed)),
        "Bagged trees": wrap("Bagged trees", BaggingClassifier(
            DecisionTreeClassifier(min_samples_leaf=50), n_estimators=30, n_jobs=-1, random_state=seed)),
        "AdaBoost": wrap("AdaBoost", AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=2), n_estimators=100, learning_rate=0.5, random_state=seed)),
        "Gradient boosting (HistGB)": wrap("Gradient boosting (HistGB)", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, min_samples_leaf=50, early_stopping=True,
            validation_fraction=0.1, random_state=seed)),
        "Linear SVM (calibrated)": wrap("Linear SVM (calibrated)", CalibratedClassifierCV(
            LinearSVC(C=0.1, dual=False), method="sigmoid", cv=3), scale=True),
        "MLP (small ANN)": wrap("MLP (small ANN)", MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=80, random_state=seed), scale=True),
    }
    if with_rbf:
        zoo["RBF SVM (10k subsample)"] = wrap("RBF SVM (10k subsample)", CalibratedClassifierCV(
            SVC(C=1.0, gamma="scale"), method="sigmoid", cv=3, ensemble=False), scale=True, max_train=10000)
    return zoo
