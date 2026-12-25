# ai-fraud-check

A small, complete fraud-check lab for a **reward-based user acquisition platform**: users install advertised games, earn rewards for reaching gameplay milestones, and cash those rewards out. Fraudsters attack every step of that flow.

The lab simulates **1000 users** (honest players and six kinds of fraud), runs a **5-layer fraud check** on them, learns from **delayed feedback**, and writes an HTML report that shows what each layer catches, what it misses, and which honest users it hurts.

Everything runs locally with **Docker Compose** (PostgreSQL + a FastAPI service + a one-shot lab container).

```
click ─► install ─► gameplay ─► milestone reward ─► cashout
  L1 Attribution   L2 Device/Network   L3 Behavior   L4 Payout/Identity
                          └──────── L5 Decision engine ────────┘
                      approve │ hold │ review │ block   (+ reasons)
                                     ▲
              feedback: reviews, chargebacks, clawbacks ─► retrain + tune
```

## Quick start

Requirements: Docker Desktop (or Docker Engine + Compose v2) and `make`.

```bash
make demo        # builds the image, starts Postgres + API, runs the whole story
make open        # opens reports/report.html
```

`make demo` does this:

| Step | What happens |
|---|---|
| 1 | Simulates **week 1**: 1000 users, about 2% install fraud and 10% post-install fraud |
| 2 | Simulates **week 2**: new users, and the fraudsters have **adapted** (slower bots, residential proxies, fewer accounts per payout account, takeovers from the victim's country) |
| 3 | Checks week 1 with rules only, then rules + anomaly model |
| 4 | Checks week 2 with what we knew in week 1 (`before_feedback`) |
| 5 | **Feedback loop** on week 1: simulated reviewers, chargebacks, clawbacks and an audit sample produce labels; a model is trained; thresholds are tuned |
| 6 | Checks week 2 again with the trained model (`after_feedback`) |
| 7 | Writes `reports/report.html` comparing all runs |

Typical result (seed 42/43):

| Run | Fraud caught | Precision | Honest users with friction |
|---|---|---|---|
| week1 / rules_only | 100% | 94% | 6 |
| week2 / before_feedback | 75% | 92% | 7 |
| week2 / after_feedback | 85% | 85% | 18 |

The last two rows are the point of the lab: fraudsters adapt, you win part of it back with feedback, and **every gain in recall has a cost in honest users hurt**.

## The real-time API

`make up` starts the API at http://localhost:8000/docs (Swagger UI). It works on world `week1` (change with `FRAUD_WORLD=week2 make up`).

```bash
# Score an existing simulated user
curl -s localhost:8000/users/u042-0007/score | jq

# A cashout request goes through the cashout gate
curl -s -X POST localhost:8000/cashouts -H 'content-type: application/json' -d '{
  "user_id": "u042-0007", "amount": 3.0, "payout_account": "wallet-abc",
  "device_id": "new-device", "ip": "203.0.113.9", "country": "BR"}' | jq
```

| Endpoint | When it is called in production |
|---|---|
| `POST /installs` | install postback arrives: attribution decision + first user decision |
| `POST /events` | gameplay telemetry (sessions, level ups, milestones) |
| `POST /cashouts` | user asks for money: approve / hold / review (+KYC) / block |
| `GET /users/{id}/score` | support / review tools |
| `POST /labels` | reviewer confirms fraud or legit; feeds the next training |

## All commands

```bash
make help
make simulate WORLD=week3 SEED=7 ADAPTED=1     # another world
make check    WORLD=week3 RUN=try1 MODE=rules  # rules | anomaly | supervised | auto
make feedback WORLD=week3 RUN=try1             # labels -> train -> tune thresholds
make report   WORLDS="week1 week3"
make psql                                       # SQL shell: SET search_path TO week1;
make test                                       # unit + end-to-end tests in the container
make clean                                      # delete all data and start over
```

Prefer a local Python? `make local-setup && make local-demo` (only Postgres runs in Docker, on `localhost:5433`).

## Where things are

| Path | What |
|---|---|
| `config/simulation.yaml` | population sizes, honest "noise", fraud evasion, adapted tactics |
| `config/rules.yaml` | every signal weight, threshold, hard rule, blacklist, scoring mode |
| `fraudcheck/simulator/` | the simulated world (the only place that knows who is a fraudster) |
| `fraudcheck/layers/` | L1-L4, one file each, each starts with an explanation |
| `fraudcheck/decision/` | L5: hard rules, ML models, engine |
| `fraudcheck/feedback/` | delayed labels, retraining, threshold tuning |
| `fraudcheck/api/` | FastAPI service |
| `fraudcheck/report/` | metrics + HTML report |
| `docs/lessons/` | the learning path, with exercises |
| `PLAN.md` | the original plan and design decisions |

Data model: each world is a Postgres **schema** (`week1`, `week2`, …) with the tables `users, ips, devices, sightings, clicks, installs, events, cashouts, decisions, labels` and `ground_truth`. The checks never read `ground_truth`; only the report and the simulated outside world do.

## Learning path

1. [Threat model](docs/lessons/01-threat-model.md)
2. [Attribution fraud (L1)](docs/lessons/02-attribution.md)
3. [Devices and networks (L2)](docs/lessons/03-device-network.md)
4. [Behavior (L3)](docs/lessons/04-behavior.md)
5. [The cashout gate (L4)](docs/lessons/05-cashout-gate.md)
6. [Decisioning (L5)](docs/lessons/06-decisioning.md)
7. [Feedback loops](docs/lessons/07-feedback-loops.md)
8. [Production checklist](docs/lessons/08-production-checklist.md)

All data is simulated. No real users, devices or payment data are involved.
