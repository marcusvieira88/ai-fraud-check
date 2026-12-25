"""Machine-learning scores that sit next to the rules. This is the "AI" part of the lab.

- Isolation Forest (unsupervised): "how unusual is this user compared with everyone?"
  Needs no labels, so it works from day one. Unusual is not the same as fraud, so it
  gets a small weight.
- Logistic Regression (supervised): "how similar is this user to users we CONFIRMED as
  fraud?" One weight per feature: simple, fast, easy to explain. It can only add
  signals up; it cannot learn "A matters only when B is also true".
- Gradient boosting (supervised): many small decision trees, each one fixing the errors
  of the previous ones (the same idea as XGBoost / LightGBM). It learns combinations
  and thresholds by itself, e.g. "rooted AND many accounts per device". Stronger, but
  harder to explain and easier to overfit when there are few labels, so it is kept
  small (shallow trees, few iterations).

Both supervised models are trained on the same labels and the same features, so the
report can compare them fairly.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudcheck.common import DATA_DIR

# One file per supervised model. The scoring mode picks which one is used.
MODEL_PATHS = {
    "supervised": DATA_DIR / "model_logistic.joblib",
    "boosting": DATA_DIR / "model_boosting.joblib",
}
SUPERVISED_MODES = tuple(MODEL_PATHS)

# numpy 2 + Apple's Accelerate BLAS print false "overflow in matmul" warnings on macOS.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

# Numeric features the models use (all produced by the 4 layers).
FEATURES = [
    # L1
    "ctit_log", "clicks_on_device", "postback_valid", "install_ip_datacenter",
    # L2
    "emulator", "rooted", "datacenter_share", "vpn_share", "accounts_per_device", "accounts_per_ip", "ring_size",
    # L3
    "sessions", "play_minutes", "levels_per_hour", "level_gap_cv", "session_gap_cv",
    "play_minutes_to_first_milestone", "milestones",
    # L4
    "n_cashouts", "payout_shared_users", "max_cashouts_per_day", "minutes_after_reward_at_first_cashout",
    "takeover_pattern",
    # layer scores
    "l1_score", "l2_score", "l3_score", "l4_score",
]

# Neutral value for "not available" (e.g. no cashout yet -> no minutes after reward).
FILL = {"level_gap_cv": 1.0, "session_gap_cv": 1.0, "play_minutes_to_first_milestone": 600.0,
        "minutes_after_reward_at_first_cashout": 1440.0}


def matrix(features: pd.DataFrame) -> pd.DataFrame:
    X = features.copy()
    X["ctit_log"] = np.log1p(X["ctit_seconds"].clip(lower=0))
    X = X.reindex(columns=FEATURES)
    return X.fillna(FILL).fillna(0.0).astype(float)


def anomaly_scores(features: pd.DataFrame, seed: int = 0) -> pd.Series:
    """0..1, higher = more unusual."""
    X = StandardScaler().fit_transform(matrix(features))
    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(X)
    raw = -forest.score_samples(X)  # higher = more anomalous
    return pd.Series(raw, index=features.index).rank(pct=True)


def new_model(mode: str):
    if mode == "supervised":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    if mode == "boosting":
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=150, learning_rate=0.08, min_samples_leaf=8,
            l2_regularization=1.0, class_weight="balanced", random_state=0,
        )
    raise ValueError(f"unknown supervised mode {mode}")


def _explain(mode: str, model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Top features. Logistic: its weights. Boosting: permutation importance
    (how much worse the model gets when one feature is shuffled)."""
    if mode == "supervised":
        w = pd.Series(model[-1].coef_[0], index=FEATURES)
    else:
        imp = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=0)
        w = pd.Series(imp.importances_mean, index=FEATURES)
    return w.sort_values(key=abs, ascending=False).head(8).round(3).to_dict()


def train_supervised(features: pd.DataFrame, labels: pd.Series, mode: str = "supervised") -> dict:
    """Train one supervised model on all labeled users and save it.

    Also reports a 5-fold cross-validated score on the labels, so you can see how well
    the model generalizes before you trust it (scores on the training data itself
    would look too good, especially for boosting).
    """
    y = labels.reindex(features.index).dropna().astype(int)
    if y.nunique() < 2:
        raise ValueError("need both fraud and legit labels to train")
    X = matrix(features.loc[y.index])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_p = cross_val_predict(new_model(mode), X, y, cv=folds, method="predict_proba")[:, 1]
    model = new_model(mode).fit(X, y)
    path = MODEL_PATHS[mode]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return {
        "n_labels": int(len(y)),
        "n_fraud": int(y.sum()),
        "cv_roc_auc": round(float(roc_auc_score(y, cv_p)), 3),
        "cv_average_precision": round(float(average_precision_score(y, cv_p)), 3),
        "top_features": _explain(mode, model, X, y),
    }


def load_supervised(mode: str = "supervised"):
    path = MODEL_PATHS[mode]
    return joblib.load(path) if Path(path).exists() else None


def supervised_scores(model, features: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict_proba(matrix(features))[:, 1], index=features.index)
