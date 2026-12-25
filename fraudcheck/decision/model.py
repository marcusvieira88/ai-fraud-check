"""Machine-learning scores that sit next to the rules.

- Isolation Forest (unsupervised): "how unusual is this user compared with everyone?"
  Needs no labels, so it works from day one. Unusual is not the same as fraud, so it
  gets a small weight.
- Logistic Regression (supervised): "how similar is this user to users we CONFIRMED as
  fraud?" Needs labels, which come from the feedback loop. Simple, fast and easy to
  explain (one weight per feature).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudcheck.common import DATA_DIR

MODEL_PATH = DATA_DIR / "model.joblib"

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
    ranks = pd.Series(raw, index=features.index).rank(pct=True)
    return ranks


def train_supervised(features: pd.DataFrame, labels: pd.Series, path: Path = MODEL_PATH) -> dict:
    y = labels.reindex(features.index).dropna().astype(int)
    if y.nunique() < 2:
        raise ValueError("need both fraud and legit labels to train")
    X = matrix(features.loc[y.index])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    model.fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    coefs = pd.Series(model[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
    return {"n_labels": int(len(y)), "n_fraud": int(y.sum()), "top_weights": coefs.head(8).round(2).to_dict()}


def load_supervised(path: Path = MODEL_PATH):
    return joblib.load(path) if Path(path).exists() else None


def supervised_scores(model, features: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict_proba(matrix(features))[:, 1], index=features.index)
