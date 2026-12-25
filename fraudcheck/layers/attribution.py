"""L1: Attribution & ad-fraud filtering.

Question: did the traffic source that got credit for this install really cause it?

Signals:
- CTIT (click-to-install time). Real users need tens of seconds to minutes to download
  and open an app. A click a few seconds before the first open means the click was
  injected (install hijacking). A very long CTIT plus lots of clicks from the same
  device means the source spams clicks hoping to get credit (click flooding).
- Click volume per device.
- Server-to-server (S2S) postback: the game server signs the install with an HMAC.
  An install without a valid signature came only from the client, which is easy to fake.
- Install from a datacenter IP.

Action in production: reject the attribution (do not pay the source) or flag it.
Note that click flooding often steals credit for a REAL user: the user is fine, the
source is not. That is why this layer has its own decision ("attribution").
"""
from __future__ import annotations

import pandas as pd

from fraudcheck.common import SignalCollector, verify_postback
from fraudcheck.storage.db import Dataset

NAME = "attribution"


def features(ds: Dataset, secret: str) -> pd.DataFrame:
    inst = ds.installs.set_index("user_id")
    ip_kind = ds.ips.set_index("ip")["kind"]
    clicks = ds.clicks.merge(ds.installs[["device_id", "install_ts"]], on="device_id")
    window = (clicks["ts"] <= clicks["install_ts"]) & (clicks["ts"] >= clicks["install_ts"] - pd.Timedelta(days=7))
    clicks_per_device = clicks[window].groupby("device_id").size()

    out = pd.DataFrame(index=inst.index)
    out["ctit_seconds"] = (inst["install_ts"] - inst["click_ts"]).dt.total_seconds()
    out["clicks_on_device"] = inst["device_id"].map(clicks_per_device).fillna(0).astype(int)
    out["postback_valid"] = [
        int(verify_postback(secret, uid, row.device_id, row.install_ts.isoformat(timespec="seconds"), row.signature))
        for uid, row in inst.iterrows()
    ]
    out["install_ip_datacenter"] = (inst["ip"].map(ip_kind) == "datacenter").astype(int)
    out["source"] = inst["source"]
    return out


def evaluate(ds: Dataset, rules: dict, secret: str) -> pd.DataFrame:
    cfg = rules["layers"][NAME]
    f = features(ds, secret)
    scores, reasons = [], []
    for _, row in f.iterrows():
        s = SignalCollector(cfg)
        if "ctit_too_short" in cfg and row.ctit_seconds < cfg["ctit_too_short"]["seconds_below"]:
            s.fire("ctit_too_short", f"{row.ctit_seconds:.0f}s")
        c = cfg.get("click_flooding")
        if c and row.ctit_seconds > c["ctit_hours_above"] * 3600 and row.clicks_on_device > c["clicks_above"]:
            s.fire("click_flooding", f"ctit {row.ctit_seconds / 3600:.0f}h, {row.clicks_on_device} clicks")
        c = cfg.get("click_volume_high")
        if c and row.clicks_on_device > c["clicks_above"]:
            s.fire("click_volume_high", f"{row.clicks_on_device} clicks")
        if not row.postback_valid:
            s.fire("unsigned_postback")
        if row.install_ip_datacenter:
            s.fire("datacenter_install_ip")
        scores.append(s.score)
        reasons.append(s.reasons)
    f["score"] = scores
    f["reasons"] = reasons
    return f
