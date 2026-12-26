"""Full pipeline against Postgres: simulate -> check -> feedback -> API.

Skipped when no database is reachable (set DATABASE_URL, or `docker compose up -d postgres`).
"""
import pytest
from sqlalchemy import text

from fraudcheck.storage.db import get_engine

WORLD = "pytest_world"


def _db_available() -> bool:
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason="Postgres not reachable")


@pytest.fixture(scope="module")
def world():
    from fraudcheck.simulator.run import simulate

    counts = simulate(WORLD, seed=42)
    yield counts
    with get_engine().begin() as c:
        c.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{WORLD}" CASCADE')


def test_simulation_has_1000_users(world):
    assert world["users"] == 1000
    assert world["installs"] == 1000


def test_rules_catch_most_fraud_with_few_false_positives(world, monkeypatch, tmp_path):
    from fraudcheck.common import load_rules
    from fraudcheck.decision import engine
    from fraudcheck.report.metrics import load_run, summarize
    from fraudcheck.storage.db import Store, load_dataset

    monkeypatch.setattr(engine, "TUNED_PATH", tmp_path / "none.yaml")
    store = Store(WORLD)
    result = engine.decide(load_dataset(store), load_rules(), mode="rules")
    store.save_decisions("pytest", result.decisions)
    s = summarize(load_run(store, "pytest"))
    assert s["recall_any_action"] >= 0.9
    assert s["precision_any_action"] >= 0.8
    assert s["honest_with_friction"] <= 0.03 * 880
    # every decision can be explained
    flagged = result.decisions[result.decisions["action"] != "approve"]
    assert all(len(r) > 0 for r in flagged["reasons"])


def test_api_scores_a_user(world, monkeypatch):
    from fastapi.testclient import TestClient

    from fraudcheck.api import app as api

    from fraudcheck.api import lab

    monkeypatch.setattr(lab, "STATE", lab.State(WORLD))
    client = TestClient(api.app)
    assert client.get("/health").json()["ok"]
    from fraudcheck.storage.db import Store

    uid = Store(WORLD).query("SELECT user_id FROM users LIMIT 1")["user_id"][0]
    body = client.get(f"/users/{uid}/score").json()
    assert body["action"] in {"approve", "hold", "review", "block"}
    assert set(body["layer_scores"]) == {"l1", "l2", "l3", "l4"}



def test_lab_ui_flow(world, monkeypatch):
    """The UI's helper endpoints: honest user is paid, a farm of shared payouts is blocked."""
    from fastapi.testclient import TestClient

    from fraudcheck.api import app as api
    from fraudcheck.api import lab

    monkeypatch.setattr(lab, "STATE", lab.State(WORLD))
    lab.STATE.mode = "rules"  # no trained model needed
    client = TestClient(api.app)
    assert client.get("/ui").status_code == 200
    play = {"levels": 30, "minutes_per_level": 5, "jitter": 1, "sessions": 4, "hours_between_sessions": 12}

    honest = client.post("/lab/install", json={"truth": "honest"}).json()["user_id"]
    d = client.post("/lab/play", json={"user_id": honest, **play}).json()
    assert d["balance"]["available"] == 2.0  # milestones at level 10 and 25
    d = client.post("/lab/cashout", json={"user_id": honest, "minutes_after_last_activity": 600}).json()
    assert d["cashout_result"]["action"] == "approve" and d["balance"]["paid_out"] == 2.0
    assert client.post("/lab/cashout", json={"user_id": honest, "amount": 5}).status_code == 400

    bot = client.post("/lab/install", json={"device": "emulator", "ip_kind": "datacenter",
                                            "signed_postback": False}).json()
    assert bot["decision"]["action"] == "block"
    assert any(r.startswith("hard:emulator_on_datacenter") for r in bot["decision"]["reasons"])

    for _ in range(3):
        uid = client.post("/lab/install", json={"truth": "bonus_farmer"}).json()["user_id"]
        client.post("/lab/play", json={"user_id": uid, **play})
        d = client.post("/lab/cashout", json={"user_id": uid, "payout_account": "paypal:farm@x"}).json()
    assert any(r.startswith("L4:shared_payout_account") for r in d["decision"]["reasons"])
    assert client.get("/lab/summary").json()["users"] > 1000

def test_feedback_trains_both_models_and_tunes_thresholds_per_model(world, monkeypatch, tmp_path):
    from fraudcheck.common import load_rules
    from fraudcheck.decision import engine
    from fraudcheck.decision import model as ml
    from fraudcheck.feedback import loop
    from fraudcheck.storage.db import Store, load_dataset

    monkeypatch.setattr(ml, "MODEL_PATHS", {m: tmp_path / f"{m}.joblib" for m in ml.SUPERVISED_MODES})
    monkeypatch.setattr(engine, "TUNED_PATH", tmp_path / "tuned.yaml")
    monkeypatch.setattr(loop, "TUNED_PATH", tmp_path / "tuned.yaml")
    store = Store(WORLD)
    store.save_decisions("fb_base", engine.decide(load_dataset(store), load_rules(), mode="rules").decisions)

    out = loop.run_feedback(WORLD, "fb_base")
    assert set(out["models"]) == {"logistic_regression", "gradient_boosting"}
    assert all(m["cv_roc_auc"] > 0.8 for m in out["models"].values())
    assert set(out["tuned_thresholds"]) == set(ml.SUPERVISED_MODES)
    for t in out["tuned_thresholds"].values():
        assert t["hold"] <= t["review"] <= t["block"]
    result = engine.decide(load_dataset(store), load_rules(), mode="boosting")
    assert result.mode == "boosting" and "fraud_probability" in result.features
