"""L4: Payout & identity checks (the cashout gate).

Question: should we send real money to this account, now, to this payout account?

Even when fraud gets past the install and gameplay checks, it has to cash out at some
point. That is the last and strongest gate.

Signals:
- Payout account shared by several users (bonus farming / multi-accounting).
  Two users per account happens in real families, so that signal is weak.
- New account that cashes out a few minutes after its first reward.
- Cashout velocity (many cashouts per day).
- Account takeover: right before the cashout, the account shows up on a NEW device,
  from a NEW country, and pays out to a NEW payout account. One of these alone is
  normal (new phone, holiday); all three together are a strong signal.

Action in production: auto-approve, delay for manual review (+ KYC/liveness check),
or freeze the account.
"""
from __future__ import annotations

import pandas as pd

from fraudcheck.common import SignalCollector
from fraudcheck.storage.db import Dataset

NAME = "payout_identity"


def _takeover(user_sightings: pd.DataFrame, user_cashouts: pd.DataFrame, hours: float) -> bool:
    for _, co in user_cashouts.iterrows():
        before = user_sightings[user_sightings["ts"] < co["ts"] - pd.Timedelta(hours=hours)]
        if before.empty:
            continue
        earlier_payouts = user_cashouts[user_cashouts["ts"] < co["ts"]]["payout_account"]
        new_device = co["device_id"] not in set(before["device_id"])
        new_country = co["country"] not in set(before["country"])
        new_payout = co["payout_account"] not in set(earlier_payouts)
        if new_device and new_country and new_payout:
            return True
    return False


def features(ds: Dataset, rules: dict) -> pd.DataFrame:
    co = ds.cashouts.copy()
    users = ds.users.set_index("user_id")
    out = pd.DataFrame(index=users.index)
    out["n_cashouts"] = co.groupby("user_id").size()
    out["cashout_total"] = co.groupby("user_id")["amount"].sum()
    users_per_payout = co.groupby("payout_account")["user_id"].nunique()
    co["payout_users"] = co["payout_account"].map(users_per_payout)
    out["payout_shared_users"] = co.groupby("user_id")["payout_users"].max()
    co["day"] = co["ts"].dt.floor("D")
    out["max_cashouts_per_day"] = co.groupby(["user_id", "day"]).size().groupby("user_id").max()

    # first cashout vs. account age and vs. the reward just before it
    first_co = co.sort_values("ts").groupby("user_id").first()
    out["account_age_h_at_first_cashout"] = (first_co["ts"] - users["created_at"]).dt.total_seconds() / 3600
    ms = ds.events[ds.events["type"] == "milestone"][["user_id", "ts"]].sort_values("ts")
    merged = pd.merge_asof(first_co.reset_index().sort_values("ts"), ms.rename(columns={"ts": "ms_ts"}),
                           left_on="ts", right_on="ms_ts", by="user_id", direction="backward")
    merged["min_after_reward"] = (merged["ts"] - merged["ms_ts"]).dt.total_seconds() / 60
    out["minutes_after_reward_at_first_cashout"] = merged.set_index("user_id")["min_after_reward"]

    hours = rules["layers"][NAME].get("account_takeover", {}).get("recent_hours", 24)
    sight = ds.sightings.groupby("user_id")
    out["takeover_pattern"] = 0
    for uid, ucos in co.groupby("user_id"):
        if uid in sight.groups and _takeover(sight.get_group(uid), ucos.sort_values("ts"), hours):
            out.loc[uid, "takeover_pattern"] = 1

    fill = {"n_cashouts": 0, "cashout_total": 0.0, "payout_shared_users": 0, "max_cashouts_per_day": 0}
    return out.fillna(fill)


def evaluate(ds: Dataset, rules: dict) -> pd.DataFrame:
    cfg = rules["layers"][NAME]
    f = features(ds, rules)
    scores, reasons = [], []
    for _, row in f.iterrows():
        s = SignalCollector(cfg)
        c = cfg.get("shared_payout_account")
        if c and row.payout_shared_users > c["users_above"]:
            s.fire("shared_payout_account", f"{int(row.payout_shared_users)} users")
        elif row.payout_shared_users == 2:
            s.fire("payout_shared_by_two")
        c = cfg.get("instant_cashout_new_account")
        if (c and row.account_age_h_at_first_cashout < c["account_age_hours_below"]
                and row.minutes_after_reward_at_first_cashout < c["minutes_after_reward_below"]):
            s.fire("instant_cashout_new_account",
                   f"{row.minutes_after_reward_at_first_cashout:.0f} min after reward, "
                   f"account {row.account_age_h_at_first_cashout:.0f}h old")
        c = cfg.get("cashout_velocity")
        if c and row.max_cashouts_per_day > c["per_day_above"]:
            s.fire("cashout_velocity", f"{int(row.max_cashouts_per_day)} per day")
        if row.takeover_pattern:
            s.fire("account_takeover", "new device + new country + new payout account")
        scores.append(s.score)
        reasons.append(s.reasons)
    f["score"] = scores
    f["reasons"] = reasons
    return f
