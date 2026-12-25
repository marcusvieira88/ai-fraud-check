"""L5: the decision engine.

    hard rules  ──fired──► block (score 100)
        │ none
        ▼
    rule score  = noisy-OR(0.3 * L1, L2, L3, L4)       (0..1)
    + ML score  = Isolation Forest, Logistic Regression or Gradient Boosting
        ▼
    risk score 0..100  ──thresholds──►  approve | hold | review | block

L1 counts only 30% for the USER decision: a bad attribution usually means the traffic
SOURCE cheated, not the user. L1 drives a separate decision: accept or reject the
attribution (do we pay the source?).

Every decision keeps the list of reasons, so a reviewer (or the user, on appeal) can
see why it was made.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fraudcheck.common import DATA_DIR, load_simulation_config, load_yaml
from fraudcheck.decision import model as ml
from fraudcheck.decision import rules as hard_rules
from fraudcheck.layers import attribution, behavior, device_network, payout_identity
from fraudcheck.storage.db import Dataset

TUNED_PATH = DATA_DIR / "tuned_thresholds.yaml"
LAYERS = [("l1", attribution), ("l2", device_network), ("l3", behavior), ("l4", payout_identity)]


@dataclass
class EngineResult:
    decisions: pd.DataFrame   # score, action, attribution, layer_scores, reasons
    features: pd.DataFrame    # every feature of every layer (input for ML and the report)
    mode: str


def thresholds(rules: dict, mode: str, use_tuned: bool = True) -> dict:
    """Thresholds from config/rules.yaml, overridden by the ones the feedback loop tuned
    for this scoring mode (each model has its own score distribution, so its own cut-offs)."""
    t = dict(rules["thresholds"])
    if use_tuned and TUNED_PATH.exists():
        t.update((load_yaml(TUNED_PATH) or {}).get(mode, {}))
    return t


def action_for(score: float, t: dict) -> str:
    if score >= t["block"]:
        return "block"
    if score >= t["review"]:
        return "review"
    if score >= t["hold"]:
        return "hold"
    return "approve"


def run_layers(ds: Dataset, rules: dict, secret: str | None = None) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    secret = secret or load_simulation_config()["postback_secret"]
    frames, reasons = [], {}
    for key, layer in LAYERS:
        res = layer.evaluate(ds, rules, secret) if layer is attribution else layer.evaluate(ds, rules)
        reasons[key] = res.pop("reasons")
        res = res.rename(columns={"score": f"{key}_score"})
        frames.append(res)
    features = pd.concat(frames, axis=1)
    features = features.loc[:, ~features.columns.duplicated()]
    return features, reasons


def decide(ds: Dataset, rules: dict, mode: str | None = None, secret: str | None = None,
           use_tuned: bool = True) -> EngineResult:
    features, layer_reasons = run_layers(ds, rules, secret)
    scoring = rules["scoring"]
    mode = mode or scoring.get("mode", "auto")
    if mode == "auto":  # best trained model available, else the label-free anomaly model
        mode = next((m for m in ("boosting", "supervised") if ml.MODEL_PATHS[m].exists()), "anomaly")
    supervised = ml.load_supervised(mode) if mode in ml.SUPERVISED_MODES else None
    if mode in ml.SUPERVISED_MODES and supervised is None:
        raise RuntimeError(f"mode={mode} but no trained model: run the feedback step first")

    w1 = scoring.get("attribution_weight_in_user_score", 0.3)
    rule_score = 1 - (1 - w1 * features["l1_score"]) * (1 - features["l2_score"]) \
        * (1 - features["l3_score"]) * (1 - features["l4_score"])
    if mode == "rules":
        risk = rule_score
    elif mode == "anomaly":
        w = scoring["anomaly_weight"]
        features["anomaly"] = ml.anomaly_scores(features)
        risk = (1 - w) * rule_score + w * features["anomaly"]
    elif mode in ml.SUPERVISED_MODES:
        w = scoring["supervised_weight"]
        features["fraud_probability"] = ml.supervised_scores(supervised, features)
        risk = (1 - w) * rule_score + w * features["fraud_probability"]
    else:
        raise ValueError(f"unknown scoring mode {mode}")

    hard = hard_rules.apply(ds, features, rules)
    t = thresholds(rules, mode, use_tuned)
    rows = {}
    for uid in features.index:
        reasons = list(hard[uid])
        for key, _ in LAYERS:
            reasons += [f"{key.upper()}:{r}" for r in layer_reasons[key][uid]]
        if mode == "anomaly" and features.at[uid, "anomaly"] > 0.97:
            reasons.append(f"ML:anomaly top {100 * (1 - features.at[uid, 'anomaly']):.0f}%")
        if mode in ml.SUPERVISED_MODES and features.at[uid, "fraud_probability"] > 0.5:
            reasons.append(f"ML:fraud_probability {features.at[uid, 'fraud_probability']:.2f}")
        score = 100.0 if hard[uid] else round(100 * float(risk[uid]), 1)
        rows[uid] = {
            "score": score,
            "action": "block" if hard[uid] else action_for(score, t),
            "attribution": "rejected" if features.at[uid, "l1_score"] >= 0.5 else "accepted",
            "layer_scores": {k: round(float(features.at[uid, f"{k}_score"]), 3) for k, _ in LAYERS},
            "reasons": reasons,
        }
    decisions = pd.DataFrame.from_dict(rows, orient="index")
    return EngineResult(decisions=decisions, features=features, mode=mode)
