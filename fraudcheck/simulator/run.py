"""Write a simulated world into a fresh Postgres schema."""
from __future__ import annotations

from pathlib import Path

from fraudcheck.common import load_simulation_config
from fraudcheck.simulator.world import World
from fraudcheck.storage.db import Store

TABLE_ORDER = ["users", "ips", "devices", "sightings", "clicks", "installs", "events", "cashouts", "ground_truth"]


def simulate(world: str = "week1", seed: int | None = None, adapted: bool = False,
             config_path: str | Path | None = None) -> dict[str, int]:
    cfg = load_simulation_config(config_path)
    rows = World(cfg, seed=seed).build(adapted=adapted)
    store = Store(world)
    store.reset()
    for table in TABLE_ORDER:
        store.insert(table, rows[table])
    return {t: len(rows[t]) for t in TABLE_ORDER}
