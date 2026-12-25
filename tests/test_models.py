"""The ML part, on synthetic features (no database)."""
import numpy as np
import pandas as pd
import pytest

from fraudcheck.decision import model as ml


@pytest.fixture
def tmp_models(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "MODEL_PATHS", {m: tmp_path / f"{m}.joblib" for m in ml.SUPERVISED_MODES})


def _features(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = [c for c in ml.FEATURES if c != "ctit_log"]
    df = pd.DataFrame(rng.normal(0, 1, (n, len(cols))), columns=cols, index=[f"u{i}" for i in range(n)])
    df["ctit_seconds"] = rng.lognormal(5, 1, n)
    # The adapted bonus farmers of week 2: a payout account shared by two (families do
    # that too) AND a cashout a few minutes after the first reward. "Minutes after reward"
    # is heavy-tailed (minutes to weeks); only a cut-off near zero matters.
    df["payout_shared_users"] = rng.integers(1, 3, n).astype(float)
    df["minutes_after_reward_at_first_cashout"] = rng.lognormal(5, 2.5, n)
    return df


def _labels(df: pd.DataFrame) -> pd.Series:
    return ((df["payout_shared_users"] == 2) & (df["minutes_after_reward_at_first_cashout"] < 15)).astype(int)


@pytest.mark.parametrize("mode", ml.SUPERVISED_MODES)
def test_both_models_train_save_and_score(tmp_models, mode):
    train = _features(300)
    info = ml.train_supervised(train, _labels(train), mode)
    assert info["n_labels"] == 300 and 0 < info["n_fraud"] < 300
    assert 0.5 <= info["cv_roc_auc"] <= 1.0
    assert len(info["top_features"]) == 8
    model = ml.load_supervised(mode)
    p = ml.supervised_scores(model, _features(50, seed=1))
    assert p.between(0, 1).all()


def test_boosting_learns_a_combination_logistic_regression_cannot(tmp_models):
    train, test = _features(400, seed=2), _features(400, seed=3)
    for mode in ml.SUPERVISED_MODES:
        ml.train_supervised(train, _labels(train), mode)
    y = _labels(test)

    def accuracy(mode):
        p = ml.supervised_scores(ml.load_supervised(mode), test)
        return float(((p > 0.5).astype(int) == y).mean())

    assert accuracy("boosting") > 0.95
    assert accuracy("boosting") > accuracy("supervised") + 0.05


def test_training_needs_both_classes(tmp_models):
    df = _features(20)
    with pytest.raises(ValueError):
        ml.train_supervised(df, pd.Series(0, index=df.index), "boosting")
