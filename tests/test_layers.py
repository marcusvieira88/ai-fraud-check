"""One small, hand-made case per important signal. No database needed."""
from datetime import timedelta

import pytest

from conftest import SECRET, T0
from fraudcheck.common import SignalCollector, noisy_or, sign_postback, verify_postback
from fraudcheck.layers import attribution, behavior, device_network, payout_identity


def reasons(res, uid):
    return [r.split(" (")[0] for r in res.loc[uid, "reasons"]]


# ---------------------------------------------------------------- common
def test_noisy_or_combines_weak_signals():
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert noisy_or([]) == 0.0


def test_shadow_signal_is_logged_but_not_scored():
    s = SignalCollector({"a": {"weight": 0.5, "shadow": True}, "b": {"weight": 0.2}})
    s.fire("a")
    s.fire("b")
    assert s.score == pytest.approx(0.2)
    assert s.reasons == ["a (shadow)", "b"]


def test_postback_signature():
    sig = sign_postback(SECRET, "u1", "d1", "2026-01-05T12:00:00")
    assert verify_postback(SECRET, "u1", "d1", "2026-01-05T12:00:00", sig)
    assert not verify_postback(SECRET, "u2", "d1", "2026-01-05T12:00:00", sig)
    assert not verify_postback(SECRET, "u1", "d1", "2026-01-05T12:00:00", None)


# ---------------------------------------------------------------- L1
def test_attribution_flags_hijack_flooding_and_spoofed_postback(builder, rules):
    builder.ip("1.1.1.1").device("d1").device("d2").device("d3").device("d4")
    builder.user("normal", device="d1", ctit_s=150)
    builder.user("hijack", device="d2", ctit_s=3)
    builder.user("flood", device="d3", ctit_s=3 * 86400, clicks=120)
    builder.user("spoofed", device="d4", signed=False)
    res = attribution.evaluate(builder.build(), rules, SECRET)
    assert res.loc["normal", "score"] == 0
    assert "ctit_too_short" in reasons(res, "hijack")
    assert {"click_flooding", "click_volume_high"} <= set(reasons(res, "flood"))
    assert "unsigned_postback" in reasons(res, "spoofed")


# ---------------------------------------------------------------- L2
def test_device_farm_is_flagged_but_mobile_carrier_ip_is_not(builder, rules):
    builder.ip("9.9.9.9", "residential").ip("5.5.5.5", "mobile").device("farm", rooted=1)
    for i in range(4):
        builder.device(f"phone{i}")
        builder.user(f"farm{i}", device="farm", ip="9.9.9.9")
        builder.user(f"mobile{i}", device=f"phone{i}", ip="5.5.5.5")  # 4 strangers behind one carrier IP
    res = device_network.evaluate(builder.build(), rules)
    assert {"accounts_per_device", "rooted_device", "accounts_per_ip"} <= set(reasons(res, "farm0"))
    assert res.loc["mobile0", "score"] == 0


def test_emulator_on_datacenter(builder, rules):
    builder.ip("8.8.8.8", "datacenter").device("emu", emulator=1)
    builder.user("bot", device="emu", ip="8.8.8.8")
    res = device_network.evaluate(builder.build(), rules)
    assert {"emulator", "datacenter_ip"} <= set(reasons(res, "bot"))


# ---------------------------------------------------------------- L3
def test_robotic_timing_vs_human_timing(builder, rules):
    import numpy as np

    rng = np.random.default_rng(1)
    builder.ip("1.1.1.1").device("d1")
    for i in range(6):  # a population of humans to build the baseline
        builder.user(f"human{i}")
        builder.session(f"human{i}", T0 + timedelta(minutes=10), rng.exponential(300, 15).tolist())
    builder.user("script")
    builder.session("script", T0 + timedelta(minutes=10), [20.0] * 30, milestone_at=10)
    res = behavior.evaluate(builder.build(), rules)
    assert {"robotic_timing", "level_speed_outlier", "fast_first_milestone"} <= set(reasons(res, "script"))
    assert "robotic_timing" not in reasons(res, "human0")


# ---------------------------------------------------------------- L4
def test_shared_payout_account_and_family_pair(builder, rules):
    builder.ip("1.1.1.1").device("d1")
    for u in ["f1", "f2", "f3", "mom", "son"]:
        builder.user(u)
    for u in ["f1", "f2", "f3"]:
        builder.cashout(u, T0 + timedelta(days=3), payout="farm-pay")
    for u in ["mom", "son"]:
        builder.cashout(u, T0 + timedelta(days=3), payout="family-pay")
    res = payout_identity.evaluate(builder.build(), rules)
    assert "shared_payout_account" in reasons(res, "f1")
    assert reasons(res, "mom") == ["payout_shared_by_two"]


def test_account_takeover_vs_traveller(builder, rules):
    builder.ip("1.1.1.1").ip("7.7.7.7", country="BR").device("own").device("attacker")
    builder.user("victim", device="own")
    builder.user("traveller", device="own")
    day5 = T0 + timedelta(days=5)
    # victim: new device + new country + new payout account just before cashout
    builder.sighting("victim", "attacker", "7.7.7.7", "BR", day5)
    builder.cashout("victim", day5 + timedelta(minutes=20), payout="new-pay", device="attacker", ip="7.7.7.7",
                    country="BR")
    # traveller: same phone and payout account, only the country is new
    builder.cashout("traveller", T0 + timedelta(days=2), payout="trav-pay", device="own")
    builder.sighting("traveller", "own", "7.7.7.7", "BR", day5)
    builder.cashout("traveller", day5 + timedelta(minutes=20), payout="trav-pay", device="own", ip="7.7.7.7",
                    country="BR")
    res = payout_identity.evaluate(builder.build(), rules)
    assert "account_takeover" in reasons(res, "victim")
    assert "account_takeover" not in reasons(res, "traveller")
