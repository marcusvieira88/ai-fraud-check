"""Real-time fraud-check API.

The batch command (`python -m fraudcheck check`) scores everyone at once. This API shows
how the same checks are called at the moments that matter in production:

    POST /installs          when an install postback arrives   -> attribution + user decision
    POST /events            gameplay telemetry (level ups, sessions, milestones)
    POST /cashouts          a cashout request: the cashout gate  -> approve | hold | review | block
    GET  /users/{id}/score  current decision + reasons
    POST /labels            confirmed outcome from a reviewer / chargeback (feeds the model)

Lab simplification: every call reloads the world and rescores it (about 1-2 s for
1000 users). Production systems keep per-user features up to date in a feature store
and score a single user in a few milliseconds.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraudcheck.common import hash_id, load_rules
from fraudcheck.decision.engine import decide
from fraudcheck.storage.db import Store, load_dataset

WORLD = os.environ.get("FRAUD_WORLD", "week1")
app = FastAPI(title="fraud-check", version="1.0", description=__doc__)


def store() -> Store:
    s = Store(WORLD)
    if not s.exists():
        raise HTTPException(503, f"world {WORLD!r} not found: run `make simulate` first")
    return s


def score_user(user_id: str) -> dict:
    s = store()
    result = decide(load_dataset(s), load_rules())
    if user_id not in result.decisions.index:
        raise HTTPException(404, f"unknown user {user_id}")
    d = result.decisions.loc[user_id]
    return {"user_id": user_id, "mode": result.mode, "score": d.score, "action": d.action,
            "attribution": d.attribution, "layer_scores": d.layer_scores, "reasons": d.reasons}


class Device(BaseModel):
    device_id: str
    model: str = "Pixel 8"
    os_version: str = "14.0"
    is_emulator: bool = False
    is_rooted: bool = False


class Install(BaseModel):
    user_id: str
    country: str = "US"
    device: Device
    ip: str
    ip_kind: str = Field("residential", description="from your IP intelligence feed")
    campaign: str = "puzzle-cpi"
    source: str = "src-01"
    click_ts: datetime
    install_ts: datetime
    signature: str | None = None


class Event(BaseModel):
    user_id: str
    ts: datetime
    type: str = Field(..., pattern="^(session_start|session_end|level_up|milestone)$")
    value: float = 0.0


class Cashout(BaseModel):
    user_id: str
    amount: float
    payout_account: str = Field(..., description="raw instrument; stored hashed")
    device_id: str
    ip: str
    country: str
    ts: datetime | None = None


class Label(BaseModel):
    user_id: str
    label: int = Field(..., ge=0, le=1)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "world": WORLD}


@app.post("/installs")
def post_install(i: Install) -> dict:
    s = store()
    s.execute("INSERT INTO users VALUES (:u, :t, :c) ON CONFLICT DO NOTHING", u=i.user_id, t=i.install_ts, c=i.country)
    s.execute("INSERT INTO ips VALUES (:ip, :k, 'AS-API', :c) ON CONFLICT DO NOTHING", ip=i.ip, k=i.ip_kind, c=i.country)
    d = i.device
    s.execute("INSERT INTO devices VALUES (:d, :m, :o, :e, :r) ON CONFLICT DO NOTHING",
              d=d.device_id, m=d.model, o=d.os_version, e=int(d.is_emulator), r=int(d.is_rooted))
    s.execute("INSERT INTO installs VALUES (:u, :d, :ip, :c, :s, :ct, :it, :sig) ON CONFLICT DO NOTHING",
              u=i.user_id, d=d.device_id, ip=i.ip, c=i.campaign, s=i.source, ct=i.click_ts, it=i.install_ts,
              sig=i.signature)
    s.execute("INSERT INTO sightings VALUES (:u, :d, :ip, :c, :t)",
              u=i.user_id, d=d.device_id, ip=i.ip, c=i.country, t=i.install_ts)
    return score_user(i.user_id)


@app.post("/events")
def post_event(e: Event) -> dict:
    store().execute("INSERT INTO events VALUES (:u, :t, :ty, :v)", u=e.user_id, t=e.ts, ty=e.type, v=e.value)
    return {"stored": True}


@app.post("/cashouts")
def post_cashout(c: Cashout) -> dict:
    s = store()
    ts = c.ts or datetime.now(UTC).replace(tzinfo=None)
    cid = "api-" + hash_id(f"{c.user_id}-{ts.isoformat()}")
    s.execute("INSERT INTO sightings VALUES (:u, :d, :ip, :c, :t)", u=c.user_id, d=c.device_id, ip=c.ip,
              c=c.country, t=ts)
    s.execute("INSERT INTO cashouts VALUES (:id, :u, :t, :a, :p, :d, :ip, :c)", id=cid, u=c.user_id, t=ts,
              a=c.amount, p=hash_id(c.payout_account), d=c.device_id, ip=c.ip, c=c.country)
    decision = score_user(c.user_id)
    decision["cashout_id"] = cid
    decision["kyc_required"] = decision["action"] == "review"
    return decision


@app.get("/users/{user_id}/score")
def get_score(user_id: str) -> dict:
    return score_user(user_id)


@app.post("/labels")
def post_label(lbl: Label) -> dict:
    store().add_labels([(lbl.user_id, lbl.label, "api")])
    return {"stored": True}
