"""Lab endpoints behind the web UI (http://localhost:9000/ui).

They wrap the production-style endpoints with helpers a person can click:
create an install with a chosen fraud pattern, play N levels at a chosen pace, request
a cashout, look at balance and decision. Everything goes into the same Postgres tables
the simulator writes, so the checks see UI users exactly like simulated users.

Time: the simulated world lives in its own calendar (January 2026). Each user has a
"clock" = their latest activity; new actions happen after it, so timing signals
(level speed, cashout right after a reward, takeover within 24 h) work as in the
simulation.
"""
from __future__ import annotations

import random
import threading
from datetime import datetime, timedelta

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from fraudcheck.common import hash_id, load_rules, load_simulation_config, sign_postback
from fraudcheck.decision.engine import EngineResult, decide
from fraudcheck.storage.db import Store, get_engine, load_dataset

router = APIRouter(prefix="/lab", tags=["lab UI"])

MODES = ["auto", "rules", "anomaly", "supervised", "boosting"]
SEGMENTS = ["honest", "attribution_fraud", "bot_install", "device_farm", "scripted_gameplay",
            "bonus_farmer", "account_takeover"]


class State:
    """Selected world + scoring mode, and a cache of the last full scoring run."""

    def __init__(self, world: str):
        self.world = world
        self.mode = "auto"
        self.version = 0                      # bumped on every write
        self._cache: tuple | None = None      # (world, mode, version, EngineResult)
        self.lock = threading.Lock()

    def store(self) -> Store:
        s = Store(self.world)
        if not s.exists():
            raise HTTPException(503, f"world {self.world!r} not found: run `make demo` (or `make simulate`) first")
        return s

    def changed(self) -> None:
        self.version += 1

    def result(self) -> EngineResult:
        with self.lock:
            key = (self.world, self.mode, self.version)
            if self._cache is None or self._cache[:3] != key:
                mode = None if self.mode == "auto" else self.mode
                try:
                    res = decide(load_dataset(self.store()), load_rules(), mode=mode)
                except RuntimeError as e:  # e.g. supervised mode without a trained model
                    raise HTTPException(409, str(e)) from e
                self._cache = (*key, res)
            return self._cache[3]


STATE: State  # set by app.py


# ----------------------------------------------------------------- helpers
def milestones() -> list[dict]:
    return sorted(load_simulation_config()["milestones"], key=lambda m: m["level"])


def ensure_lab_tables(s: Store) -> None:
    s.execute("""CREATE TABLE IF NOT EXISTS lab_cashout_status (
                   cashout_id TEXT PRIMARY KEY, action TEXT NOT NULL, risk_score DOUBLE PRECISION,
                   decided_at TIMESTAMP NOT NULL DEFAULT now())""")


def user_clock(s: Store, uid: str) -> datetime:
    row = s.query("""SELECT GREATEST(
                       (SELECT max(ts) FROM events WHERE user_id = :u),
                       (SELECT max(ts) FROM sightings WHERE user_id = :u),
                       (SELECT max(ts) FROM cashouts WHERE user_id = :u),
                       (SELECT max(install_ts) FROM installs WHERE user_id = :u)) AS t""", u=uid)
    t = row["t"].iloc[0]
    if pd.isna(t):
        raise HTTPException(404, f"unknown user {uid}")
    return pd.Timestamp(t).to_pydatetime()


def world_clock(s: Store) -> datetime:
    t = s.query("SELECT max(install_ts) AS t FROM installs")["t"].iloc[0]
    return pd.Timestamp(t).to_pydatetime() if not pd.isna(t) else datetime(2026, 1, 5)


def balance(s: Store, uid: str) -> dict:
    ensure_lab_tables(s)
    earned = float(s.query("SELECT coalesce(sum(value), 0) AS v FROM events WHERE user_id = :u AND type = 'milestone'",
                           u=uid)["v"].iloc[0])
    co = s.query("""SELECT c.cashout_id, c.ts, c.amount, c.payout_account, c.device_id, c.ip, c.country,
                           coalesce(l.action, 'paid (simulated)') AS status
                    FROM cashouts c LEFT JOIN lab_cashout_status l USING (cashout_id)
                    WHERE c.user_id = :u ORDER BY c.ts""", u=uid)
    paid = float(co.loc[co.status.isin(["approve", "paid (simulated)"]), "amount"].sum())
    pending = float(co.loc[co.status.isin(["hold", "review"]), "amount"].sum())
    refused = float(co.loc[co.status == "block", "amount"].sum())
    co["ts"] = co["ts"].astype(str)
    return {"earned": round(earned, 2), "paid_out": round(paid, 2), "pending": round(pending, 2),
            "refused": round(refused, 2), "available": round(earned - paid - pending, 2),
            "cashouts": co.to_dict("records")}


def decision_of(uid: str) -> dict:
    res = STATE.result()
    if uid not in res.decisions.index:
        raise HTTPException(404, f"unknown user {uid}")
    d = res.decisions.loc[uid]
    return {"mode": res.mode, "score": float(d.score), "action": d.action, "attribution": d.attribution,
            "layer_scores": d.layer_scores, "reasons": list(d.reasons)}


# ----------------------------------------------------------------- read endpoints
@router.get("/state")
def get_state() -> dict:
    with get_engine().connect() as conn:
        worlds = [r[0] for r in conn.exec_driver_sql(
            "SELECT table_schema FROM information_schema.tables WHERE table_name = 'installs' ORDER BY 1")]
    return {"world": STATE.world, "mode": STATE.mode, "worlds": worlds, "modes": MODES, "segments": SEGMENTS,
            "milestones": milestones()}


class StateIn(BaseModel):
    world: str | None = None
    mode: str | None = None


@router.post("/state")
def set_state(st: StateIn) -> dict:
    if st.world:
        if not Store(st.world).exists():
            raise HTTPException(404, f"world {st.world} not found")
        STATE.world = st.world
    if st.mode:
        if st.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {MODES}")
        STATE.mode = st.mode
    STATE.changed()
    return get_state()


@router.get("/summary")
def summary() -> dict:
    s = STATE.store()
    res = STATE.result()
    d = res.decisions[["action"]].copy()
    truth = s.query("SELECT * FROM ground_truth").set_index("user_id")["segment"]
    d["truth"] = truth.reindex(d.index).fillna("unknown")
    d["fraud"] = d["truth"].ne("honest") & d["truth"].ne("unknown")
    flagged = d["action"].ne("approve")
    known = d["truth"].ne("unknown")
    tp = int((flagged & d.fraud).sum())
    return {
        "mode": res.mode, "users": len(d), "actions": d["action"].value_counts().to_dict(),
        "fraud_caught": tp, "fraud_total": int(d.fraud.sum()),
        "honest_with_friction": int((flagged & ~d.fraud & known).sum()),
        "by_segment": d.groupby("truth").apply(
            lambda g: {"users": len(g), "flagged": int(g.action.ne("approve").sum())}, include_groups=False).to_dict(),
    }


@router.get("/users")
def list_users(q: str = "", action: str = "", truth: str = "", limit: int = 200) -> list[dict]:
    s = STATE.store()
    res = STATE.result().decisions
    gt = s.query("SELECT * FROM ground_truth").set_index("user_id")["segment"]
    earned = s.query("SELECT user_id, sum(value) AS v FROM events WHERE type = 'milestone' GROUP BY 1") \
        .set_index("user_id")["v"]
    created = s.query("SELECT user_id, created_at, country FROM users").set_index("user_id")
    df = res[["score", "action", "attribution", "reasons"]].copy()
    df["truth"] = gt.reindex(df.index).fillna("unknown")
    df["earned"] = earned.reindex(df.index).fillna(0).round(2)
    df["country"] = created["country"].reindex(df.index)
    df["created_at"] = created["created_at"].reindex(df.index).astype(str)
    if q:
        df = df[df.index.str.contains(q, case=False, regex=False)]
    if action:
        df = df[df.action == action]
    if truth:
        df = df[df.truth == truth]
    df = df.sort_values(["created_at", "score"], ascending=[False, False]).head(limit)
    df["n_reasons"] = df.reasons.map(len)
    return [{"user_id": uid, **{k: (v if k != "reasons" else v[:3]) for k, v in row.items()}}
            for uid, row in df.iterrows()]


@router.get("/users/{uid}")
def user_detail(uid: str) -> dict:
    s = STATE.store()
    user = s.query("SELECT * FROM users WHERE user_id = :u", u=uid)
    if user.empty:
        raise HTTPException(404, f"unknown user {uid}")
    inst = s.query("""SELECT i.*, d.model, d.is_emulator, d.is_rooted, p.kind AS ip_kind
                      FROM installs i JOIN devices d USING (device_id) LEFT JOIN ips p USING (ip)
                      WHERE user_id = :u""", u=uid)
    sightings = s.query("""SELECT s.device_id, s.ip, coalesce(p.kind, '?') AS ip_kind, s.country,
                                  count(*) AS times, min(s.ts) AS first_seen, max(s.ts) AS last_seen
                           FROM sightings s LEFT JOIN ips p USING (ip) WHERE user_id = :u
                           GROUP BY 1, 2, 3, 4 ORDER BY first_seen""", u=uid)
    events = s.query("SELECT ts, type, value FROM events WHERE user_id = :u ORDER BY ts DESC LIMIT 40", u=uid)
    stats = s.query("""SELECT count(*) FILTER (WHERE type = 'level_up') AS level,
                              count(*) FILTER (WHERE type = 'session_start') AS sessions
                       FROM events WHERE user_id = :u""", u=uid).iloc[0]
    device_users = s.query("""SELECT count(DISTINCT user_id) AS n FROM sightings
                              WHERE device_id IN (SELECT device_id FROM sightings WHERE user_id = :u)""", u=uid)
    labels = s.query("SELECT label, source, ts FROM labels WHERE user_id = :u ORDER BY id", u=uid)
    truth = s.query("SELECT segment FROM ground_truth WHERE user_id = :u", u=uid)
    for df in (inst, sightings, events, labels):
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].astype(str)
    return {
        "user_id": uid, "country": user.country.iloc[0], "created_at": str(user.created_at.iloc[0]),
        "clock": str(user_clock(s, uid)), "truth": truth.segment.iloc[0] if not truth.empty else "unknown",
        "level": int(stats.level), "sessions": int(stats.sessions),
        "accounts_on_same_devices": int(device_users.n.iloc[0]),
        "install": inst.to_dict("records")[0] if not inst.empty else None,
        "sightings": sightings.to_dict("records"), "events": events.to_dict("records"),
        "labels": labels.to_dict("records"), "balance": balance(s, uid), "decision": decision_of(uid),
    }


# ----------------------------------------------------------------- write endpoints
class InstallIn(BaseModel):
    user_id: str | None = None
    country: str = "US"
    device: str = Field("new", description="new | emulator | reuse:<user_id> (same phone as another account)")
    rooted: bool = False
    ip_kind: str = Field("residential", pattern="^(residential|mobile|vpn|datacenter)$")
    shared_ip_of: str | None = Field(None, description="use the same IP as this user")
    ctit_seconds: float = 90
    extra_clicks: int = Field(0, ge=0, le=500, description="clicks from the same device before the install")
    signed_postback: bool = True
    truth: str = Field("honest", description="what this user really is (only the report reads it)")


@router.post("/install")
def lab_install(i: InstallIn) -> dict:
    s = STATE.store()
    rnd = random.Random()
    uid = i.user_id or f"ui-{rnd.randrange(16**6):06x}"
    if not s.query("SELECT 1 FROM users WHERE user_id = :u", u=uid).empty:
        raise HTTPException(409, f"user {uid} exists")
    ts = world_clock(s) + timedelta(minutes=rnd.randint(1, 30))
    install_ts = ts.replace(microsecond=0)
    click_ts = install_ts - timedelta(seconds=i.ctit_seconds)

    if i.device.startswith("reuse:"):
        other = i.device.split(":", 1)[1]
        dev = s.query("SELECT device_id FROM installs WHERE user_id = :u", u=other)
        if dev.empty:
            raise HTTPException(404, f"no install for user {other}")
        device_id = dev.device_id.iloc[0]
    else:
        device_id = "dev-" + hash_id(f"{uid}-{rnd.random()}")[:12]
        s.execute("INSERT INTO devices VALUES (:d, :m, '14.0', :e, :r)", d=device_id,
                  m="Android SDK x86" if i.device == "emulator" else "Pixel 8",
                  e=int(i.device == "emulator"), r=int(i.rooted))

    if i.shared_ip_of:
        ip_row = s.query("SELECT ip FROM installs WHERE user_id = :u", u=i.shared_ip_of)
        if ip_row.empty:
            raise HTTPException(404, f"no install for user {i.shared_ip_of}")
        ip = ip_row.ip.iloc[0]
    else:
        ip = f"10.{rnd.randint(0, 255)}.{rnd.randint(0, 255)}.{rnd.randint(1, 254)}"
        s.execute("INSERT INTO ips VALUES (:ip, :k, 'AS-UI', :c) ON CONFLICT DO NOTHING", ip=ip, k=i.ip_kind,
                  c=i.country)

    secret = load_simulation_config()["postback_secret"]
    sig = sign_postback(secret, uid, device_id, install_ts.isoformat(timespec="seconds")) if i.signed_postback else None
    s.execute("INSERT INTO users VALUES (:u, :t, :c)", u=uid, t=install_ts, c=i.country)
    s.execute("INSERT INTO installs VALUES (:u, :d, :ip, 'puzzle-cpi', 'src-ui', :ct, :it, :sig)",
              u=uid, d=device_id, ip=ip, ct=click_ts, it=install_ts, sig=sig)
    s.execute("INSERT INTO sightings VALUES (:u, :d, :ip, :c, :t)", u=uid, d=device_id, ip=ip, c=i.country,
              t=install_ts)
    clicks = [(f"ui-click-{hash_id(f'{uid}-{n}')[:12]}", device_id, ip, "puzzle-cpi", "src-ui",
               click_ts - timedelta(minutes=rnd.randint(1, 3 * 24 * 60)) if n else click_ts)
              for n in range(1 + i.extra_clicks)]
    s.insert("clicks", clicks)
    if i.truth:
        s.execute("INSERT INTO ground_truth VALUES (:u, :t) ON CONFLICT (user_id) DO UPDATE SET segment = :t",
                  u=uid, t=i.truth)
    STATE.changed()
    return user_detail(uid)


class PlayIn(BaseModel):
    user_id: str
    levels: int = Field(10, ge=1, le=200)
    minutes_per_level: float = Field(6.0, gt=0, description="honest median is about 5-8 min")
    jitter: float = Field(1.0, ge=0, le=1, description="randomness of timing: 0 = robot-perfect, 1 = human-like "
                          "(exponential gaps, like the simulated players)")
    sessions: int = Field(2, ge=1, le=20)
    hours_between_sessions: float = Field(8, ge=0)


@router.post("/play")
def lab_play(p: PlayIn) -> dict:
    s = STATE.store()
    rnd = random.Random()
    t = user_clock(s, p.user_id) + timedelta(minutes=5)
    level = int(s.query("SELECT count(*) AS n FROM events WHERE user_id = :u AND type = 'level_up'",
                        u=p.user_id).n.iloc[0])
    last = s.query("SELECT device_id, ip, country FROM sightings WHERE user_id = :u ORDER BY ts DESC LIMIT 1",
                   u=p.user_id).iloc[0]
    rewards = {m["level"]: m["reward"] for m in milestones()}
    rows, sightings, gained = [], [], []

    def gap() -> float:  # mean 1; coefficient of variation ~= jitter (constant .. exponential)
        return (1 - p.jitter) + p.jitter * rnd.expovariate(1.0)
    per_session = [p.levels // p.sessions + (1 if k < p.levels % p.sessions else 0) for k in range(p.sessions)]
    for k, n in enumerate(per_session):
        if k:
            t += timedelta(hours=max(p.hours_between_sessions * gap(), 0.05))
        rows.append((p.user_id, t, "session_start", 0.0))
        sightings.append((p.user_id, last.device_id, last.ip, last.country, t))
        for _ in range(n):
            t += timedelta(minutes=p.minutes_per_level * max(0.05, gap()))
            level += 1
            rows.append((p.user_id, t, "level_up", float(level)))
            if level in rewards:
                rows.append((p.user_id, t, "milestone", float(rewards[level])))
                gained.append({"level": level, "reward": rewards[level]})
        t += timedelta(minutes=1)
        rows.append((p.user_id, t, "session_end", 0.0))
    s.insert("events", rows)
    s.insert("sightings", sightings)
    STATE.changed()
    out = user_detail(p.user_id)
    out["play_result"] = {"levels_played": p.levels, "new_level": level, "milestones_reached": gained}
    return out


class CashoutIn(BaseModel):
    user_id: str
    amount: float | None = Field(None, gt=0, description="default: the whole available balance")
    payout_account: str = Field("", description="empty = the user's usual account")
    new_device: bool = False
    country: str | None = None
    ip_kind: str = "residential"
    minutes_after_last_activity: float = Field(60, ge=0)


@router.post("/cashout")
def lab_cashout(c: CashoutIn) -> dict:
    s = STATE.store()
    ensure_lab_tables(s)
    rnd = random.Random()
    if decision_of(c.user_id)["action"] == "block":
        raise HTTPException(403, "account is blocked: cashouts are refused (a reviewer can mark it legit)")
    bal = balance(s, c.user_id)
    amount = round(c.amount if c.amount is not None else bal["available"], 2)
    if amount <= 0 or amount > bal["available"] + 1e-9:
        raise HTTPException(400, f"not enough balance: available {bal['available']:.2f}, requested {amount:.2f}. "
                                 "Play levels to reach a milestone first.")
    last = s.query("SELECT device_id, ip, country FROM sightings WHERE user_id = :u ORDER BY ts DESC LIMIT 1",
                   u=c.user_id).iloc[0]
    country = c.country or last.country
    device_id, ip = last.device_id, last.ip
    if c.new_device:
        device_id = "dev-" + hash_id(f"{c.user_id}-takeover-{rnd.random()}")[:12]
        s.execute("INSERT INTO devices VALUES (:d, 'Galaxy S23', '14.0', 0, 0)", d=device_id)
    if c.new_device or country != last.country:
        ip = f"10.{rnd.randint(0, 255)}.{rnd.randint(0, 255)}.{rnd.randint(1, 254)}"
        s.execute("INSERT INTO ips VALUES (:ip, :k, 'AS-UI', :c) ON CONFLICT DO NOTHING", ip=ip, k=c.ip_kind,
                  c=country)
    if c.payout_account:
        payout = hash_id(c.payout_account)
    else:
        prev = s.query("SELECT payout_account FROM cashouts WHERE user_id = :u ORDER BY ts LIMIT 1", u=c.user_id)
        payout = prev.payout_account.iloc[0] if not prev.empty else hash_id(f"paypal:{c.user_id}@example.com")
    ts = (user_clock(s, c.user_id) + timedelta(minutes=c.minutes_after_last_activity)).replace(microsecond=0)
    cid = "ui-" + hash_id(f"{c.user_id}-{ts.isoformat()}-{rnd.random()}")[:16]
    s.execute("INSERT INTO sightings VALUES (:u, :d, :ip, :c, :t)", u=c.user_id, d=device_id, ip=ip, c=country, t=ts)
    s.execute("INSERT INTO cashouts VALUES (:id, :u, :t, :a, :p, :d, :ip, :c)", id=cid, u=c.user_id, t=ts,
              a=amount, p=payout, d=device_id, ip=ip, c=country)
    STATE.changed()
    d = decision_of(c.user_id)  # the cashout itself is evidence (instant cashout, shared payout, takeover)
    s.execute("INSERT INTO lab_cashout_status (cashout_id, action, risk_score) VALUES (:id, :a, :r)",
              id=cid, a=d["action"], r=d["score"])
    out = user_detail(c.user_id)
    out["cashout_result"] = {"cashout_id": cid, "amount": amount, "action": d["action"],
                             "kyc_required": d["action"] == "review"}
    return out


class ReviewIn(BaseModel):
    user_id: str
    fraud: bool
    cashout_id: str | None = Field(None, description="pending cashout to settle with this decision")


@router.post("/review")
def lab_review(r: ReviewIn) -> dict:
    """A human reviewer's verdict: stored as a label (training data for the next `make feedback`)
    and, if given, settles a held cashout (approve -> paid, fraud -> refused)."""
    s = STATE.store()
    ensure_lab_tables(s)
    s.add_labels([(r.user_id, int(r.fraud), "manual_review")])
    if r.cashout_id:
        s.execute("UPDATE lab_cashout_status SET action = :a WHERE cashout_id = :id",
                  a="block" if r.fraud else "approve", id=r.cashout_id)
    return user_detail(r.user_id)
