"""Small helpers shared by all modules."""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

FRAUD_SEGMENTS = [
    "attribution_fraud",
    "bot_install",
    "device_farm",
    "scripted_gameplay",
    "bonus_farmer",
    "account_takeover",
]


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_rules(path: str | Path | None = None) -> dict:
    return load_yaml(path or CONFIG_DIR / "rules.yaml")


def load_simulation_config(path: str | Path | None = None) -> dict:
    return load_yaml(path or CONFIG_DIR / "simulation.yaml")


def sign_postback(secret: str, user_id: str, device_id: str, install_ts: str) -> str:
    """HMAC the game server adds to a server-to-server install postback."""
    msg = f"{user_id}|{device_id}|{install_ts}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def verify_postback(secret: str, user_id: str, device_id: str, install_ts: str, signature: str | None) -> bool:
    if not signature:
        return False
    return hmac.compare_digest(sign_postback(secret, user_id, device_id, install_ts), signature)


def hash_id(value: str) -> str:
    """Identifiers such as payout accounts are stored hashed, never in clear text."""
    return hashlib.sha256(value.encode()).hexdigest()[:16]


@dataclass
class SignalCollector:
    """Collects the signals that fired for one user in one layer and combines them.

    Combination is a noisy-OR: score = 1 - prod(1 - weight) over fired, non-shadow signals.
    """

    config: dict
    reasons: list[str] = field(default_factory=list)
    _keep: float = 1.0

    def fire(self, name: str, detail: str = "") -> None:
        cfg = self.config.get(name)
        if cfg is None:
            return  # signal removed from config = disabled
        text = f"{name}" + (f" ({detail})" if detail else "")
        if cfg.get("shadow"):
            self.reasons.append(text + " (shadow)")
            return
        self.reasons.append(text)
        self._keep *= 1.0 - float(cfg.get("weight", 0.0))

    @property
    def score(self) -> float:
        return round(1.0 - self._keep, 4)


def noisy_or(scores) -> float:
    keep = 1.0
    for s in scores:
        keep *= 1.0 - float(s)
    return 1.0 - keep
