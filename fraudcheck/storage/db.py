"""PostgreSQL storage.

Each simulated "world" (for example one week of traffic) lives in its own Postgres
schema: `week1`, `week2`, ... That way you can train on one week and test on the next.

The fraud checks read every table except `ground_truth`. That table holds the real
segment of each simulated user and is used only by the report and by the simulated
outside world in fraudcheck/feedback (reviewers, chargebacks).

Connection: env var DATABASE_URL, default = the Postgres from docker-compose.yml.
"""
from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

DEFAULT_URL = "postgresql+psycopg://fraud:fraud@localhost:5433/fraudcheck"  # the docker compose Postgres

SCHEMA = """
CREATE TABLE users (
    user_id     TEXT PRIMARY KEY,
    created_at  TIMESTAMP NOT NULL,
    country     TEXT NOT NULL
);
-- IP reputation feed (in production: an external IP intelligence provider).
CREATE TABLE ips (
    ip      TEXT PRIMARY KEY,
    kind    TEXT NOT NULL,          -- residential | mobile | vpn | datacenter
    asn     TEXT NOT NULL,
    country TEXT NOT NULL
);
CREATE TABLE devices (
    device_id   TEXT PRIMARY KEY,   -- hashed device fingerprint
    model       TEXT NOT NULL,
    os_version  TEXT NOT NULL,
    is_emulator INTEGER NOT NULL,
    is_rooted   INTEGER NOT NULL
);
-- Every time a user is seen on a device + IP.
CREATE TABLE sightings (
    user_id   TEXT NOT NULL,
    device_id TEXT NOT NULL,
    ip        TEXT NOT NULL,
    country   TEXT NOT NULL,
    ts        TIMESTAMP NOT NULL
);
CREATE INDEX ON sightings(user_id);
CREATE TABLE clicks (
    click_id  TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    ip        TEXT NOT NULL,
    campaign  TEXT NOT NULL,
    source    TEXT NOT NULL,        -- the traffic source (publisher) that sent the click
    ts        TIMESTAMP NOT NULL
);
CREATE INDEX ON clicks(device_id);
CREATE TABLE installs (
    user_id    TEXT PRIMARY KEY,
    device_id  TEXT NOT NULL,
    ip         TEXT NOT NULL,
    campaign   TEXT NOT NULL,
    source     TEXT NOT NULL,
    click_ts   TIMESTAMP NOT NULL,  -- the click that got the credit
    install_ts TIMESTAMP NOT NULL,
    signature  TEXT                 -- HMAC from the game server (S2S postback); NULL = client only
);
CREATE TABLE events (
    user_id TEXT NOT NULL,
    ts      TIMESTAMP NOT NULL,
    type    TEXT NOT NULL,          -- session_start | session_end | level_up | milestone
    value   DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE INDEX ON events(user_id, ts);
CREATE TABLE cashouts (
    cashout_id      TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    ts              TIMESTAMP NOT NULL,
    amount          DOUBLE PRECISION NOT NULL,
    payout_account  TEXT NOT NULL,  -- hashed payment instrument
    device_id       TEXT NOT NULL,
    ip              TEXT NOT NULL,
    country         TEXT NOT NULL
);
CREATE TABLE ground_truth (
    user_id TEXT PRIMARY KEY,
    segment TEXT NOT NULL
);
CREATE TABLE decisions (
    run          TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    score        DOUBLE PRECISION NOT NULL,
    action       TEXT NOT NULL,     -- approve | hold | review | block
    attribution  TEXT NOT NULL,     -- accepted | rejected
    layer_scores JSONB NOT NULL,
    reasons      JSONB NOT NULL,
    created_at   TIMESTAMP NOT NULL DEFAULT now(),
    PRIMARY KEY (run, user_id)
);
CREATE TABLE labels (
    id      BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    label   INTEGER NOT NULL,       -- 1 = fraud, 0 = legit
    source  TEXT NOT NULL,          -- manual_review | chargeback | clawback | audit_sample | api
    ts      TIMESTAMP NOT NULL DEFAULT now()
);
"""

_engines: dict[str, Engine] = {}


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


def get_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    if url not in _engines:
        _engines[url] = create_engine(url, pool_pre_ping=True)
    return _engines[url]


class Store:
    """Access to one world (= one Postgres schema)."""

    def __init__(self, world: str = "week1", url: str | None = None):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", world):
            raise ValueError(f"invalid world name: {world!r} (use lowercase letters, digits, _)")
        self.world = world
        self.engine = get_engine(url)

    @contextmanager
    def begin(self) -> Connection:
        with self.engine.begin() as conn:
            conn.exec_driver_sql(f'SET LOCAL search_path TO "{self.world}"')
            yield conn

    def exists(self) -> bool:
        with self.engine.connect() as conn:
            return bool(conn.execute(
                text("SELECT 1 FROM information_schema.tables WHERE table_schema = :s AND table_name = 'users'"),
                {"s": self.world},
            ).first())

    def reset(self) -> None:
        """Drop and recreate the world's schema with empty tables."""
        with self.engine.begin() as conn:
            conn.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{self.world}" CASCADE')
            conn.exec_driver_sql(f'CREATE SCHEMA "{self.world}"')
            conn.exec_driver_sql(f'SET LOCAL search_path TO "{self.world}"')
            conn.exec_driver_sql(SCHEMA)

    def insert(self, table: str, rows: list[tuple]) -> None:
        if not rows:
            return
        placeholders = ",".join(["%s"] * len(rows[0]))
        with self.begin() as conn:
            conn.exec_driver_sql(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    def query(self, sql: str, **params) -> pd.DataFrame:
        with self.begin() as conn:
            return pd.read_sql_query(text(sql), conn, params=params)

    def execute(self, sql: str, **params) -> None:
        with self.begin() as conn:
            conn.execute(text(sql), params)

    # ------------------------------------------------------------ decisions
    def save_decisions(self, run: str, decisions: pd.DataFrame) -> None:
        rows = [
            (run, uid, float(d.score), d.action, d.attribution, json.dumps(d.layer_scores), json.dumps(d.reasons))
            for uid, d in decisions.iterrows()
        ]
        with self.begin() as conn:
            conn.execute(text("DELETE FROM decisions WHERE run = :run"), {"run": run})
            conn.exec_driver_sql(
                "INSERT INTO decisions (run, user_id, score, action, attribution, layer_scores, reasons) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)", rows)

    def add_labels(self, rows: list[tuple[str, int, str]]) -> None:
        if rows:
            with self.begin() as conn:
                conn.exec_driver_sql("INSERT INTO labels (user_id, label, source) VALUES (%s, %s, %s)", rows)


@dataclass
class Dataset:
    """Everything the fraud checks may look at. Note: no ground truth here."""

    users: pd.DataFrame
    ips: pd.DataFrame
    devices: pd.DataFrame
    sightings: pd.DataFrame
    clicks: pd.DataFrame
    installs: pd.DataFrame
    events: pd.DataFrame
    cashouts: pd.DataFrame


TABLES = ["users", "ips", "devices", "sightings", "clicks", "installs", "events", "cashouts"]


def load_dataset(store: Store) -> Dataset:
    frames = {}
    with store.begin() as conn:
        for table in TABLES:
            frames[table] = pd.read_sql_query(text(f"SELECT * FROM {table}"), conn)
    frames["events"] = frames["events"].sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    return Dataset(**frames)


def load_ground_truth(store: Store) -> pd.Series:
    return store.query("SELECT * FROM ground_truth").set_index("user_id")["segment"]


def load_labels(store: Store) -> pd.Series:
    """Latest label per user."""
    df = store.query("SELECT user_id, label FROM labels ORDER BY id")
    return df.groupby("user_id")["label"].last()
