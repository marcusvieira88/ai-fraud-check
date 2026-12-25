"""L3: Behavioral & post-install validation.

Question: does this look like a human playing the game, or like a script farming rewards?

An install alone does not prove a real player. Rewards paid on gameplay milestones
(cost per engagement) are where most fraud in gaming happens, so we look at HOW the
milestones were reached:
- Level speed compared with everyone else, using a robust z-score
  (median and MAD instead of mean and std, so the fraudsters themselves do not move
  the baseline much).
- Timing regularity: the coefficient of variation (CV = std / mean) of the time between
  level ups. Humans are irregular (CV around 1). Scripts are very regular (CV near 0).
- Session regularity: a script that starts a session every 4 hours exactly.
- First milestone reached after very little play time.
- No activity at all after install (weak signal: many real users never open the app).

Action in production: hold or revoke milestone rewards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraudcheck.common import SignalCollector
from fraudcheck.storage.db import Dataset

NAME = "behavior"


def _cv(values: np.ndarray) -> float:
    if len(values) < 2 or values.mean() == 0:
        return np.nan
    return float(values.std() / values.mean())


def _per_user(ev: pd.DataFrame) -> dict:
    ev = ev.sort_values("ts")
    starts = ev.loc[ev["type"] == "session_start", "ts"]
    ends = ev.loc[ev["type"] == "session_end", "ts"]
    n = min(len(starts), len(ends))
    play_minutes = float((ends.values[:n] - starts.values[:n]).astype("timedelta64[s]").astype(float).sum() / 60)

    # gaps between level ups inside the same session
    session_no = (ev["type"] == "session_start").cumsum()
    lv = ev[ev["type"] == "level_up"].assign(session=session_no)
    gaps = lv.groupby("session")["ts"].diff().dt.total_seconds().dropna().values
    session_gaps = starts.diff().dt.total_seconds().dropna().values

    # play time until the first milestone
    first_ms = ev.loc[ev["type"] == "milestone", "ts"]
    minutes_to_first_ms = np.nan
    if len(first_ms):
        t_ms = first_ms.iloc[0]
        total = 0.0
        for s, e in zip(starts.values[:n], ends.values[:n]):
            s, e = pd.Timestamp(s), pd.Timestamp(e)
            if s >= t_ms:
                break
            total += (min(e, t_ms) - s).total_seconds() / 60
        minutes_to_first_ms = total

    levels = int((ev["type"] == "level_up").sum())
    return {
        "sessions": int(len(starts)),
        "play_minutes": play_minutes,
        "levels": levels,
        "levels_per_hour": levels / (play_minutes / 60) if play_minutes > 0 else 0.0,
        "level_gap_cv": _cv(gaps),
        "n_level_gaps": int(len(gaps)),
        "session_gap_cv": _cv(session_gaps),
        "play_minutes_to_first_milestone": minutes_to_first_ms,
        "milestones": int((ev["type"] == "milestone").sum()),
    }


def features(ds: Dataset) -> pd.DataFrame:
    rows = {uid: _per_user(ev) for uid, ev in ds.events.groupby("user_id")}
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(ds.users["user_id"])
    out[["sessions", "play_minutes", "levels", "levels_per_hour", "n_level_gaps", "milestones"]] = (
        out[["sessions", "play_minutes", "levels", "levels_per_hour", "n_level_gaps", "milestones"]].fillna(0)
    )
    # Robust z-score of level speed among users who actually played.
    played = out.loc[out["levels"] >= 5, "levels_per_hour"]
    med = played.median()
    mad = (played - med).abs().median() * 1.4826 or 1.0
    out["level_speed_z"] = (out["levels_per_hour"] - med) / mad
    return out


def evaluate(ds: Dataset, rules: dict) -> pd.DataFrame:
    cfg = rules["layers"][NAME]
    f = features(ds)
    scores, reasons = [], []
    for _, row in f.iterrows():
        s = SignalCollector(cfg)
        c = cfg.get("level_speed_outlier")
        if c and row.levels >= 5 and row.level_speed_z > c["robust_z_above"]:
            s.fire("level_speed_outlier", f"{row.levels_per_hour:.0f} levels/h, z={row.level_speed_z:.1f}")
        c = cfg.get("robotic_timing")
        if c and row.n_level_gaps >= c["min_events"] and row.level_gap_cv < c["cv_below"]:
            s.fire("robotic_timing", f"cv={row.level_gap_cv:.2f}")
        c = cfg.get("regular_sessions")
        if c and row.sessions >= c["min_sessions"] and row.session_gap_cv < c["cv_below"]:
            s.fire("regular_sessions", f"cv={row.session_gap_cv:.2f}")
        c = cfg.get("fast_first_milestone")
        if c and row.play_minutes_to_first_milestone < c["play_minutes_below"]:
            s.fire("fast_first_milestone", f"{row.play_minutes_to_first_milestone:.0f} min")
        if row.sessions == 0:
            s.fire("no_post_install_activity")
        scores.append(s.score)
        reasons.append(s.reasons)
    f["score"] = scores
    f["reasons"] = reasons
    return f
