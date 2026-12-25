"""Helpers to build tiny hand-made datasets, so each layer can be tested without a database."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from fraudcheck.common import load_rules, sign_postback
from fraudcheck.storage.db import Dataset

SECRET = "test-secret"
T0 = datetime(2026, 1, 5, 12, 0, 0)


class Builder:
    def __init__(self):
        self.t = {k: [] for k in ["users", "ips", "devices", "sightings", "clicks", "installs", "events", "cashouts"]}

    def ip(self, ip, kind="residential", country="US"):
        self.t["ips"].append({"ip": ip, "kind": kind, "asn": "AS-T", "country": country})
        return self

    def device(self, device_id, emulator=0, rooted=0):
        self.t["devices"].append({"device_id": device_id, "model": "Pixel 8", "os_version": "14.0",
                                  "is_emulator": emulator, "is_rooted": rooted})
        return self

    def user(self, uid, device="d1", ip="1.1.1.1", country="US", ctit_s=120, signed=True, clicks=1):
        install_ts = T0
        self.t["users"].append({"user_id": uid, "created_at": install_ts, "country": country})
        sig = sign_postback(SECRET, uid, device, install_ts.isoformat(timespec="seconds")) if signed else None
        self.t["installs"].append({"user_id": uid, "device_id": device, "ip": ip, "campaign": "c", "source": "s",
                                   "click_ts": install_ts - timedelta(seconds=ctit_s), "install_ts": install_ts,
                                   "signature": sig})
        for i in range(clicks):
            self.t["clicks"].append({"click_id": f"{uid}-{i}", "device_id": device, "ip": ip, "campaign": "c",
                                     "source": "s", "ts": install_ts - timedelta(seconds=ctit_s + i)})
        self.sighting(uid, device, ip, country, install_ts)
        return self

    def sighting(self, uid, device, ip, country, ts):
        self.t["sightings"].append({"user_id": uid, "device_id": device, "ip": ip, "country": country, "ts": ts})
        return self

    def session(self, uid, start, level_gaps_s, first_level=1, milestone_at=None):
        ev = self.t["events"]
        ev.append({"user_id": uid, "ts": start, "type": "session_start", "value": 0})
        t, level = start, first_level - 1
        for g in level_gaps_s:
            t = t + timedelta(seconds=g)
            level += 1
            ev.append({"user_id": uid, "ts": t, "type": "level_up", "value": level})
            if milestone_at == level:
                ev.append({"user_id": uid, "ts": t, "type": "milestone", "value": 0.5})
        ev.append({"user_id": uid, "ts": t + timedelta(seconds=1), "type": "session_end", "value": 0})
        return self

    def cashout(self, uid, ts, payout="p1", device="d1", ip="1.1.1.1", country="US", amount=1.0):
        n = len(self.t["cashouts"])
        self.t["cashouts"].append({"cashout_id": f"co{n}", "user_id": uid, "ts": ts, "amount": amount,
                                   "payout_account": payout, "device_id": device, "ip": ip, "country": country})
        return self

    def build(self) -> Dataset:
        cols = {
            "users": ["user_id", "created_at", "country"],
            "ips": ["ip", "kind", "asn", "country"],
            "devices": ["device_id", "model", "os_version", "is_emulator", "is_rooted"],
            "sightings": ["user_id", "device_id", "ip", "country", "ts"],
            "clicks": ["click_id", "device_id", "ip", "campaign", "source", "ts"],
            "installs": ["user_id", "device_id", "ip", "campaign", "source", "click_ts", "install_ts", "signature"],
            "events": ["user_id", "ts", "type", "value"],
            "cashouts": ["cashout_id", "user_id", "ts", "amount", "payout_account", "device_id", "ip", "country"],
        }
        frames = {k: pd.DataFrame(v, columns=cols[k]) for k, v in self.t.items()}
        for k, c in [("events", "ts"), ("sightings", "ts"), ("clicks", "ts"), ("cashouts", "ts")]:
            frames[k][c] = pd.to_datetime(frames[k][c])
        return Dataset(**frames)


@pytest.fixture
def builder() -> Builder:
    return Builder()


@pytest.fixture
def rules() -> dict:
    return load_rules()
