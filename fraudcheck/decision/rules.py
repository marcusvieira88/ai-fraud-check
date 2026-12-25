"""Deterministic (hard) rules. They run before any score and always give the same answer.

Use hard rules only for cases that are clear on their own: a blacklisted payout account,
a speed no human can reach, an emulator running on a cloud server.
"""
from __future__ import annotations

import pandas as pd

from fraudcheck.storage.db import Dataset


def apply(ds: Dataset, features: pd.DataFrame, rules: dict) -> pd.Series:
    """Returns, per user, a list of hard rules that fired (empty list = none)."""
    cfg = rules.get("hard_rules", {})
    hits: dict[str, list[str]] = {uid: [] for uid in features.index}

    c = cfg.get("impossible_level_speed")
    if c:
        for uid in features.index[(features["levels"] >= 10) & (features["levels_per_hour"] > c["levels_per_hour_above"])]:
            hits[uid].append(f"hard:impossible_level_speed ({features.at[uid, 'levels_per_hour']:.0f} levels/h)")

    if "emulator_on_datacenter" in cfg:
        for uid in features.index[(features["emulator"] > 0) & (features["datacenter_share"] > 0)]:
            hits[uid].append("hard:emulator_on_datacenter")

    bl = cfg.get("blacklist", {}) or {}
    for col, key, df in [
        ("ip", "ips", ds.sightings),
        ("device_id", "devices", ds.sightings),
        ("payout_account", "payout_accounts", ds.cashouts),
    ]:
        listed = set(bl.get(key) or [])
        if listed:
            for uid in df.loc[df[col].isin(listed), "user_id"].unique():
                hits[uid].append(f"hard:blacklisted_{key}")

    return pd.Series(hits)
