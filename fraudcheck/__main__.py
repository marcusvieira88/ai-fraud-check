"""Command line: python -m fraudcheck <command>

    simulate  --world week1 [--seed 42] [--adapted]   create 1000 simulated users
    check     --world week1 --run NAME [--mode ...] [--default-thresholds]
                                                      run the fraud check for every user
    feedback  --world week1 --run NAME                labels -> train both models -> tune thresholds
    report    week1 [week2 ...]                       write reports/report.html
    demo                                              all of the above, end to end
    reset-learning                                    delete the trained model and tuned thresholds
"""
from __future__ import annotations

import argparse
import json
import time

from fraudcheck.common import load_rules
from fraudcheck.decision import model as ml
from fraudcheck.decision.engine import TUNED_PATH, decide
from fraudcheck.feedback.loop import run_feedback
from fraudcheck.report.html import build_report
from fraudcheck.report.metrics import load_run, summarize
from fraudcheck.simulator.run import simulate
from fraudcheck.storage.db import Store, load_dataset


def cmd_simulate(world: str, seed: int | None, adapted: bool) -> None:
    t = time.time()
    counts = simulate(world, seed=seed, adapted=adapted)
    print(f"[simulate] world={world} seed={seed} adapted={adapted} rows={counts} ({time.time() - t:.1f}s)")


def cmd_check(world: str, run: str, mode: str | None, use_tuned: bool = True) -> None:
    t = time.time()
    store = Store(world)
    result = decide(load_dataset(store), load_rules(), mode=mode, use_tuned=use_tuned)
    store.save_decisions(run, result.decisions)
    s = summarize(load_run(store, run))
    actions = result.decisions["action"].value_counts().to_dict()
    thr = "tuned" if use_tuned and TUNED_PATH.exists() and result.mode in ml.SUPERVISED_MODES else "default"
    print(f"[check] world={world} run={run} mode={result.mode} thresholds={thr} actions={actions} "
          f"fraud_caught={s['recall_any_action']:.0%} precision={s['precision_any_action']:.0%} "
          f"honest_with_friction={s['honest_with_friction']} ({time.time() - t:.1f}s)")


def cmd_feedback(world: str, run: str) -> None:
    out = run_feedback(world, run)
    print(f"[feedback] world={world} from run={run}")
    print(json.dumps(out, indent=2))


def cmd_reset_learning() -> None:
    for p in (*ml.MODEL_PATHS.values(), TUNED_PATH):
        if p.exists():
            p.unlink()
    print("[reset-learning] removed trained model and tuned thresholds")


def cmd_demo() -> None:
    print("== Fraud check demo: week 1 (learn) -> week 2 (fraudsters adapt) ==")
    cmd_reset_learning()
    cmd_simulate("week1", 42, adapted=False)
    cmd_simulate("week2", 43, adapted=True)
    cmd_check("week1", "rules_only", "rules")
    cmd_check("week1", "rules_plus_anomaly", "anomaly")
    cmd_check("week2", "before_feedback", "anomaly")
    cmd_feedback("week1", "rules_plus_anomaly")
    # Same labels, two models; each with config thresholds and with tuned thresholds.
    # The pairs separate "what the model adds" from "what threshold tuning adds".
    cmd_check("week2", "logistic_default_thr", "supervised", use_tuned=False)
    cmd_check("week2", "logistic_tuned_thr", "supervised")
    cmd_check("week2", "boosting_default_thr", "boosting", use_tuned=False)
    cmd_check("week2", "boosting_tuned_thr", "boosting")
    out = build_report(["week1", "week2"])
    print(f"[report] {out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="fraudcheck", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--world", default="week1")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--adapted", action="store_true", help="fraudsters hide better (they learned from bans)")
    c = sub.add_parser("check")
    c.add_argument("--world", default="week1")
    c.add_argument("--run", default="manual")
    c.add_argument("--mode", choices=["rules", "anomaly", "supervised", "boosting", "auto"], default=None)
    c.add_argument("--default-thresholds", action="store_true", help="ignore tuned thresholds")
    f = sub.add_parser("feedback")
    f.add_argument("--world", default="week1")
    f.add_argument("--run", required=True)
    r = sub.add_parser("report")
    r.add_argument("worlds", nargs="*", default=["week1"])
    sub.add_parser("demo")
    sub.add_parser("reset-learning")
    a = p.parse_args()

    if a.cmd == "simulate":
        cmd_simulate(a.world, a.seed, a.adapted)
    elif a.cmd == "check":
        cmd_check(a.world, a.run, a.mode, use_tuned=not a.default_thresholds)
    elif a.cmd == "feedback":
        cmd_feedback(a.world, a.run)
    elif a.cmd == "report":
        print(f"[report] {build_report(a.worlds)}")
    elif a.cmd == "demo":
        cmd_demo()
    elif a.cmd == "reset-learning":
        cmd_reset_learning()


if __name__ == "__main__":
    main()
