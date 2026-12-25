"""Feedback loop: labels arrive late and only for some users. We learn from them anyway.

In production, you rarely know the truth at decision time. It shows up later, and with
bias:
- Users we BLOCKED or sent to REVIEW get looked at by a human (and maybe a KYC check),
  so we learn the truth for them. Reviewers are good but not perfect.
- Fraud we APPROVED shows up weeks later as a chargeback (the payout bounced or was
  disputed) or as an advertiser clawback (the advertiser refuses to pay for fake installs).
  Only part of it is ever discovered.
- Honest users we approved are almost never labeled. A small random AUDIT SAMPLE fixes
  part of this bias; without it the model never sees enough "legit" examples.

This module plays that outside world. It is the only code (besides the report) that
reads ground_truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from fraudcheck.common import load_rules
from fraudcheck.decision import model as ml
from fraudcheck.decision.engine import TUNED_PATH, decide
from fraudcheck.storage.db import Store, load_dataset, load_ground_truth, load_labels

REVIEWER_ACCURACY = 0.95
HOLD_REVIEW_SHARE = 0.5
LATE_DISCOVERY_RATE = 0.6
AUDIT_SAMPLE_RATE = 0.10


def collect_labels(store: Store, run: str, seed: int = 7) -> dict[str, int]:
    """Simulate the outside world producing labels for the decisions of `run`."""
    rng = np.random.default_rng(seed)
    dec = store.query("SELECT user_id, action, attribution FROM decisions WHERE run = :run", run=run)
    if dec.empty:
        raise RuntimeError(f"no decisions for run {run!r}: run the check first")
    truth = load_ground_truth(store)
    paid = set(store.query("SELECT DISTINCT user_id FROM cashouts")["user_id"])
    rows, counts = [], {}

    def add(uid: str, label: int, source: str) -> None:
        rows.append((uid, int(label), source))
        counts[source] = counts.get(source, 0) + 1

    for d in dec.itertuples():
        is_fraud = truth[d.user_id] != "honest"
        reviewed = d.action in ("block", "review") or (d.action == "hold" and rng.random() < HOLD_REVIEW_SHARE)
        if reviewed:
            correct = rng.random() < REVIEWER_ACCURACY
            add(d.user_id, is_fraud if correct else not is_fraud, "manual_review")
        elif is_fraud and rng.random() < LATE_DISCOVERY_RATE:
            add(d.user_id, 1, "chargeback" if d.user_id in paid else "clawback")
        elif not is_fraud and rng.random() < AUDIT_SAMPLE_RATE:
            add(d.user_id, 0, "audit_sample")
    store.execute("DELETE FROM labels WHERE source <> 'api'")
    store.add_labels(rows)
    return counts


def _lowest_threshold(scores: pd.Series, y: pd.Series, w: pd.Series, min_precision: float, floor: float) -> float:
    """Lowest score threshold whose (weighted) precision is >= min_precision."""
    for t in np.arange(floor, 100, 1.0):
        flagged = scores >= t
        if flagged.sum() >= 3 and np.average(y[flagged], weights=w[flagged]) >= min_precision:
            return float(t)
    return 99.0


def tune_thresholds(scores: pd.Series, labels: pd.DataFrame) -> dict:
    """Pick thresholds from labeled users: block needs very high precision, hold much less.

    Labeled users are NOT a random sample: we label almost everything we flag, but only
    10% of the honest users we approve (the audit sample). Counted naively, the labels
    contain far too few honest users and every threshold looks more precise than it is.
    Fix: inverse propensity weighting. Each audit-sample label stands for
    1 / AUDIT_SAMPLE_RATE users, the others for 1.
    """
    lab = labels[labels.index.isin(scores.index)]
    y = lab["label"].astype(float)
    w = np.where(lab["source"] == "audit_sample", 1.0 / AUDIT_SAMPLE_RATE, 1.0)
    w = pd.Series(w, index=lab.index)
    s = scores.loc[lab.index]
    block = _lowest_threshold(s, y, w, 0.95, 50)
    review = min(block, _lowest_threshold(s, y, w, 0.60, 30))
    hold = min(review, _lowest_threshold(s, y, w, 0.30, 20))
    return {"block": block, "review": review, "hold": hold}


def run_feedback(world: str, run: str) -> dict:
    """Labels -> train BOTH supervised models on the same labels -> tune thresholds per model."""
    store = Store(world)
    counts = collect_labels(store, run)
    labels = load_labels(store)
    rules = load_rules()
    ds = load_dataset(store)
    detailed = store.query("SELECT user_id, label, source FROM labels ORDER BY id").groupby("user_id").last()

    # Features from the current rules, for every user that has a label.
    base = decide(ds, rules, mode="rules")
    models, tuned = {}, {}
    for mode in ml.SUPERVISED_MODES:
        models[mode] = ml.train_supervised(base.features, labels, mode)
        # Re-score with the new model (config thresholds) and tune its thresholds on the labeled users.
        scored = decide(ds, rules, mode=mode, use_tuned=False)
        tuned[mode] = tune_thresholds(scored.decisions["score"], detailed)

    TUNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNED_PATH.write_text(
        "# Written by the feedback loop, one block per model.\n"
        "# Delete this file to go back to config/rules.yaml.\n"
        + yaml.safe_dump(tuned)
    )
    return {"labels_by_source": counts, "models": {"logistic_regression": models["supervised"],
                                                   "gradient_boosting": models["boosting"]},
            "tuned_thresholds": tuned}
