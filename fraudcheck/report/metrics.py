"""Evaluation of a decision run against the ground truth.

"Caught" means the right outcome for the segment:
- honest:            approve, and attribution accepted (anything else is a false positive)
- attribution_fraud: attribution rejected (the USER may be fine; the source cheated)
- every other fraud: any action other than approve
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from fraudcheck.common import FRAUD_SEGMENTS
from fraudcheck.storage.db import Store, load_ground_truth

ACTIONS = ["approve", "hold", "review", "block"]


def load_run(store: Store, run: str) -> pd.DataFrame:
    dec = store.query("SELECT user_id, score, action, attribution, layer_scores, reasons FROM decisions WHERE run = :r",
                      r=run).set_index("user_id")
    for col in ("layer_scores", "reasons"):
        dec[col] = dec[col].apply(lambda v: v if isinstance(v, (dict, list)) else json.loads(v))
    dec["segment"] = load_ground_truth(store)
    dec = dec[dec["segment"].notna()].copy()  # users added through the API have no ground truth
    paid = store.query("SELECT user_id, SUM(amount) AS paid FROM cashouts GROUP BY user_id").set_index("user_id")["paid"]
    dec["cashout"] = paid.reindex(dec.index).fillna(0.0)
    dec["fraud"] = dec["segment"] != "honest"
    dec["caught"] = [
        (r.action != "approve") if r.segment not in ("honest", "attribution_fraud")
        else (r.attribution == "rejected") if r.segment == "attribution_fraud"
        else False
        for r in dec.itertuples()
    ]
    return dec


def summarize(dec: pd.DataFrame) -> dict:
    user_fraud = dec[dec["segment"].isin([s for s in FRAUD_SEGMENTS if s != "attribution_fraud"])]
    honest = dec[dec["segment"] == "honest"]
    flagged = dec[dec["action"] != "approve"]
    strong = dec[dec["action"].isin(["review", "block"])]

    def precision(df):
        return float(df["fraud"].mean()) if len(df) else 0.0

    attr = dec[dec["attribution"] == "rejected"]
    attr_fraud = dec[dec["segment"] == "attribution_fraud"]
    return {
        "users": len(dec),
        "fraud_users": int(dec["fraud"].sum()),
        "recall_any_action": float(user_fraud["caught"].mean()) if len(user_fraud) else 0.0,
        "precision_any_action": precision(flagged),
        "recall_review_block": float(user_fraud["action"].isin(["review", "block"]).mean()) if len(user_fraud) else 0.0,
        "precision_review_block": precision(strong),
        "honest_with_friction": int((honest["action"] != "approve").sum()),
        "honest_blocked": int((honest["action"] == "block").sum()),
        "attribution_recall": float((attr_fraud["attribution"] == "rejected").mean()) if len(attr_fraud) else 0.0,
        "attribution_precision": float((attr["segment"] == "attribution_fraud").mean()) if len(attr) else 0.0,
        "fraud_paid": float(user_fraud.loc[user_fraud["action"] == "approve", "cashout"].sum()),
        "fraud_stopped": float(user_fraud.loc[user_fraud["action"] != "approve", "cashout"].sum()),
        "honest_payout_delayed": float(honest.loc[honest["action"] != "approve", "cashout"].sum()),
    }


def segment_table(dec: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(dec["segment"], dec["action"]).reindex(columns=ACTIONS, fill_value=0)
    t["attribution_rejected"] = dec.groupby("segment")["attribution"].apply(lambda a: int((a == "rejected").sum()))
    t["caught"] = dec.groupby("segment")["caught"].sum().astype(int)
    t["users"] = dec.groupby("segment").size()
    order = ["honest"] + [s for s in FRAUD_SEGMENTS if s in t.index]
    return t.reindex(order)


def layer_table(dec: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Share of each segment that each layer flags (layer score >= threshold)."""
    ls = pd.DataFrame(dec["layer_scores"].tolist(), index=dec.index)
    flagged = (ls >= threshold).groupby(dec["segment"]).mean()
    order = ["honest"] + [s for s in FRAUD_SEGMENTS if s in flagged.index]
    return flagged.reindex(order)


def top_reasons(dec: pd.DataFrame, mask: pd.Series, n: int = 8) -> list[tuple[str, int]]:
    c = Counter(r.split(" (")[0] for rs in dec.loc[mask, "reasons"] for r in rs if "(shadow)" not in r)
    return c.most_common(n)
