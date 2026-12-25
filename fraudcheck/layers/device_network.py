"""L2: Device, emulator & network intelligence.

Question: is this a real person on a real phone, or a farm, an emulator or a bot server?

Signals:
- Emulator / rooted device flags (in production: device attestation APIs + SDK checks).
- IP reputation: datacenter (cloud server) or VPN/proxy.
- How many accounts were seen on the same device or the same IP. Mobile carrier IPs
  and VPN exit IPs are skipped: carriers put thousands of real users behind one IP
  (CGNAT) and VPN providers do the same, so counting them would block honest users.
- Linked ring: accounts connected through a shared device, IP or payout account. We
  build a graph and find its connected components with union-find.

Action in production: block sign-up, shadow-throttle rewards, flag the whole ring.
"""
from __future__ import annotations

import pandas as pd

from fraudcheck.common import SignalCollector
from fraudcheck.storage.db import Dataset

NAME = "device_network"
SHARED_BY_DESIGN = {"mobile", "vpn"}  # many unrelated users behind one IP


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def ring_sizes(ds: Dataset) -> pd.Series:
    """Size of the group of accounts linked by device, IP (not mobile/VPN) or payout account."""
    ip_kind = ds.ips.set_index("ip")["kind"]
    uf = UnionFind()
    links = []
    s = ds.sightings
    links += [(u, "d:" + d) for u, d in zip(s["user_id"], s["device_id"])]
    shared_ips = s[~s["ip"].map(ip_kind).isin(SHARED_BY_DESIGN)]
    links += [(u, "ip:" + ip) for u, ip in zip(shared_ips["user_id"], shared_ips["ip"])]
    links += [(u, "pay:" + p) for u, p in zip(ds.cashouts["user_id"], ds.cashouts["payout_account"])]
    for user, node in links:
        uf.union("u:" + user, node)
    roots = pd.Series({u: uf.find("u:" + u) for u in ds.users["user_id"]})
    user_roots = roots.value_counts()
    return roots.map(user_roots)


def features(ds: Dataset) -> pd.DataFrame:
    ip_kind = ds.ips.set_index("ip")["kind"]
    s = ds.sightings.merge(ds.devices, on="device_id", how="left")
    s["ip_kind"] = s["ip"].map(ip_kind)

    users_per_device = s.groupby("device_id")["user_id"].nunique()
    countable = s[~s["ip_kind"].isin(SHARED_BY_DESIGN)]
    users_per_ip = countable.groupby("ip")["user_id"].nunique()
    s["device_accounts"] = s["device_id"].map(users_per_device)
    s["ip_accounts"] = s["ip"].map(users_per_ip).fillna(0)

    g = s.groupby("user_id")
    out = pd.DataFrame({
        "emulator": g["is_emulator"].max(),
        "rooted": g["is_rooted"].max(),
        "datacenter_share": g["ip_kind"].apply(lambda k: (k == "datacenter").mean()),
        "vpn_share": g["ip_kind"].apply(lambda k: (k == "vpn").mean()),
        "accounts_per_device": g["device_accounts"].max(),
        "accounts_per_ip": g["ip_accounts"].max(),
        "n_devices": g["device_id"].nunique(),
    })
    out["ring_size"] = ring_sizes(ds)
    return out.reindex(ds.users["user_id"]).fillna(0)


def evaluate(ds: Dataset, rules: dict) -> pd.DataFrame:
    cfg = rules["layers"][NAME]
    f = features(ds)
    scores, reasons = [], []
    for _, row in f.iterrows():
        s = SignalCollector(cfg)
        if row.emulator:
            s.fire("emulator")
        if row.rooted:
            s.fire("rooted_device")
        if row.datacenter_share > 0:
            s.fire("datacenter_ip", f"{row.datacenter_share:.0%} of sessions")
        if row.vpn_share > 0.5:
            s.fire("vpn_ip", f"{row.vpn_share:.0%} of sessions")
        if "accounts_per_device" in cfg and row.accounts_per_device > cfg["accounts_per_device"]["above"]:
            s.fire("accounts_per_device", f"{int(row.accounts_per_device)} accounts")
        if "accounts_per_ip" in cfg and row.accounts_per_ip > cfg["accounts_per_ip"]["above"]:
            s.fire("accounts_per_ip", f"{int(row.accounts_per_ip)} accounts")
        if "linked_ring" in cfg and row.ring_size > cfg["linked_ring"]["size_above"]:
            s.fire("linked_ring", f"{int(row.ring_size)} linked accounts")
        scores.append(s.score)
        reasons.append(s.reasons)
    f["score"] = scores
    f["reasons"] = reasons
    return f
