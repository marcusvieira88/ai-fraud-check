# Fraud-check learning project: plan

**Goal:** learn how a complete, layered fraud check works on a reward-based user acquisition (UA) platform, where users install and play advertised games and earn rewards they can cash out. Everything runs locally with a small, simple setup:
- a **simulator** that creates **1000 users** (honest users and several kinds of fraudsters) together with their clicks, installs, devices, gameplay and cashout requests
- a **fraud-check service** with one module per defense layer, plus a decision engine that combines them
- a **feedback loop** that uses confirmed fraud labels to tune thresholds
- step-by-step lessons and an evaluation report that shows what each layer catches and what it misses

**Location:** `infra/fraud-check/` (this folder becomes the root of https://github.com/marcusvieira88/ai-fraud-check)

---

## 1. Architecture decisions

| Decision | Choice | Why |
|---|---|---|
| Language | **Python 3.12** | Already installed, easy to read, good data/ML libraries. |
| API | **FastAPI** (`/events`, `/score`, `/cashout`, `/labels`) | Shows real-time scoring the way a production fraud service is called. |
| Storage | **PostgreSQL 16** (SQLAlchemy + psycopg), one **schema per simulated world** (`week1`, `week2`) | Same database as production systems; schemas make it easy to train on one week and test on the next. |
| Rules | Plain Python rules + a **YAML file** for thresholds and blacklists | Rules and thresholds can change without changing code, as they do in production. |
| ML score | **scikit-learn**: Isolation Forest (unsupervised) + Logistic Regression and Gradient Boosting (supervised, trained on the same labels) | Shows both cases (before and after labels exist) and compares a simple, explainable model with a stronger one. |
| Report | Generated **static HTML report** (precision, recall and cost per layer) | One command, nothing to host, easy to compare runs. |
| Run | **Docker Compose** (`postgres`, `api`, one-shot `lab`) + `make` targets | `make demo` starts everything locally and runs the whole lab. |
| Ground truth | The simulator stores each user's true type in a separate table that the checks **never read** | Lets us measure detection quality honestly. |

### The simulated population (1000 users)

Fraud rates follow typical mobile gaming numbers: about **2% install fraud** and about **5 to 12% post-install fraud** (post-install abuse is the main attack surface when rewards are paid on gameplay milestones).

| Segment | Users | What it does | Layer that should catch it |
|---|---|---|---|
| Honest players | ~880 | Normal click-to-install times, real devices, human play sessions, varied cashouts | none (they must **not** be blocked) |
| Click flooders / install hijackers | ~10 | Thousands of clicks, click-to-install time that is too short or too long | 1. Attribution |
| Bot installs | ~10 | Datacenter IPs, emulators, no real engagement | 1 + 2 |
| Device farm | ~40 (1 operator) | Many accounts on a few devices/IPs, rooted devices, VPN | 2. Device & network |
| Scripted gameplay | ~40 | Hits milestones too fast, sessions with perfect regular timing, levels progress at impossible speed | 3. Behavioral |
| Bonus farmers / multi-accounts | ~15 | Several accounts that share one payment account | 4. Payout & identity |
| Account takeover | ~5 | A normal account suddenly gets a new device, country and payout account, then cashes out | 4 |

Numbers are configurable in `config/simulation.yaml` (a seed makes runs repeatable).

---

## 2. How the fraud check works (the 5 layers)

```
click ─► install ─► gameplay events ─► milestone reward ─► cashout request
  │         │              │                  │                  │
  ▼         ▼              ▼                  ▼                  ▼
[L1 Attribution] [L2 Device/Network] [L3 Behavior]  ──►  [L4 Payout/Identity]
         \______________________|___________________________/
                                ▼
                 [L5 Decision engine: rules + ML score]
                                ▼
        approve │ hold rewards │ manual review │ block/ban
                                ▲
              feedback: chargebacks, advertiser clawbacks,
              confirmed bans ─► retrain + tune thresholds
```

**L1. Attribution & ad-fraud filtering**
- Click-to-install time (CTIT) distribution: very short = injection/hijacking, very long tail = click flooding.
- Click volume per device/IP, IP/ASN reputation (datacenter ranges).
- Server-to-server postback check: events that arrive only from the client (no signed server postback) are treated as possibly spoofed (we sign postbacks with HMAC).
- Action: reject the attribution or flag the install.

**L2. Device, emulator & network intelligence**
- Device fingerprint (model, OS, screen, build) and how consistent it is over time.
- Emulator/root flags, VPN/proxy/datacenter IP.
- Graph of shared identifiers (device ID, IP, payout account) to find multi-account rings.
- Action: block sign-up, shadow-throttle rewards (user sees no error, earns slower), flag the ring.

**L3. Behavioral & post-install validation**
- Time in game, how fast milestones are reached, session rhythm compared with the population baseline (z-scores).
- Very regular timing between events (bots are too regular), sudden spikes from one region/source.
- Action: hold or revoke engagement (milestone) rewards.

**L4. Payout & identity checks (cashout gate)**
- Payout account shared by several users, cashout velocity, first cashout right after a big reward.
- Account takeover signs: new device + new country + new payout account shortly before cashout.
- Simulated KYC/liveness step for high-risk cashouts (it is a stub, no real identity provider).
- Action: auto-approve, delay for manual review, or freeze/ban.

**L5. Decisioning & feedback loop**
- Deterministic rules first (hard blacklist, impossible velocity), so the system always gives the same answer for clear cases.
- Then a 0 to 100 risk score from the layer signals + ML model, mapped to actions by thresholds in `config/rules.yaml`.
- Every decision stores its **reasons** (which rules/features fired), so it can be explained.
- Feedback: a script simulates chargebacks, advertiser clawbacks and manual review results arriving later, writes them as labels, retrains the supervised model and suggests new thresholds. Running the report again shows the improvement.

---

## 3. Repository layout

```
ai-fraud-check/                  (= infra/fraud-check)
├── README.md                    # quick start + learning path
├── PLAN.md                      # this file
├── Makefile                     # setup / simulate / check / report / feedback / api / test / clean
├── requirements*.txt            # pinned dependencies
├── pyproject.toml               # project + pytest config
├── Dockerfile, docker-compose.yml  # postgres + api + lab containers
├── config/
│   ├── simulation.yaml          # segment sizes, seed, fraud rates
│   └── rules.yaml               # thresholds, blacklists, action mapping
├── fraudcheck/
│   ├── simulator/               # generates users, clicks, installs, events, cashouts
│   ├── storage/                 # Postgres schema + helpers
│   ├── layers/
│   │   ├── attribution.py       # L1
│   │   ├── device_network.py    # L2
│   │   ├── behavior.py          # L3
│   │   └── payout_identity.py   # L4
│   ├── decision/
│   │   ├── rules.py             # deterministic rules
│   │   ├── model.py             # Isolation Forest + Logistic Regression
│   │   └── engine.py            # L5: combine, score, decide, explain
│   ├── feedback/                # late labels, retraining, threshold tuning
│   ├── api/                     # FastAPI app
│   └── report/                  # metrics + HTML report
├── tests/                       # unit tests per layer + one end-to-end test
└── docs/
    └── lessons/01..08-*.md
```

---

## 4. Implementation phases

**Phase 0: Setup**
- Create the Python project (pinned versions), Dockerfile, Docker Compose (Postgres + API + lab), Makefile, `git init`, remote `marcusvieira88/ai-fraud-check`.

**Phase 1: Simulator and data model**
- Tables: users, devices, clicks, installs, events, cashouts, decisions, labels, ground_truth.
- Generate the 1000 users with the segments above. Fraud patterns are made to be realistic, not obvious (some honest users also use a VPN, some fraudsters look clean), so precision and recall are not perfect.

**Phase 2: Layers 1 to 4**
- One module per layer. Each returns `signals` (named numbers and flags) and a list of reasons.
- Unit tests for each layer with small hand-written cases.

**Phase 3: Decision engine (L5) and API**
- Rules, then risk score, then action. Decisions are stored with their reasons.
- FastAPI endpoints for real-time checks on install, milestone and cashout. A batch mode scores all 1000 users.

**Phase 4: Report and feedback loop**
- HTML report: confusion matrix per layer and overall, precision/recall, false positives (honest users hurt), money paid to fraud vs. money saved, top reasons.
- Feedback script: late labels, then retrain and tune thresholds, then report again (before/after).

**Phase 5: Docs, then commit and push**
- README with quick start; lessons written as hands-on exercises.
- Commit and push to `main` on `marcusvieira88/ai-fraud-check`.

---

## 5. Learning path (docs/lessons)

1. **Threat model**: who attacks a rewarded UA platform, from both sides (traffic we buy and traffic we sell to advertisers), and why post-install abuse is higher than install fraud in gaming.
2. **Attribution fraud**: CTIT, click flooding, install hijacking, signed S2S postbacks. Exercise: change the CTIT threshold and watch precision/recall change.
3. **Devices and networks**: fingerprinting, emulators, datacenter IPs, finding a device farm with a shared-identifier graph.
4. **Behavior**: baselines and z-scores, why bots are too regular. Exercise: make the bot add random delays and see what still catches it.
5. **Cashout gate**: shared payout accounts, velocity, account takeover, when to ask for KYC.
6. **Decisioning**: rules vs. ML scores, thresholds, explainable reasons, the cost of false positives (honest users who get blocked complain and leave).
7. **Feedback loops**: delayed labels, retraining, threshold tuning, why fraudsters adapt.
8. **Production checklist**: low latency at the request path vs. batch scoring, shadow mode before enforcing a new rule, rule versioning, audit log, manual review queue, privacy (store hashed identifiers only), monitoring the alert rate, and when a real attribution / device-intelligence vendor replaces our simple version.

---

## 6. Best practices this project will demonstrate

- Layered defense: no single signal decides alone, except hard rules.
- Every decision is explainable (stored reasons) and reproducible (versioned config + seed).
- False positives are measured as carefully as missed fraud.
- Graduated actions (throttle, hold, review) instead of only block/allow.
- New rules can run in **shadow mode** (score and log, no action) before they are enforced.
- Personal identifiers are hashed; only simulated data is used.

---

## 7. Decisions taken

1. **GitHub:** push to the existing public repo `marcusvieira88/ai-fraud-check` as `marcusvieira88`.
2. **Commit author:** `marcusvieira88` with the GitHub noreply email.
3. **ML:** Isolation Forest + Logistic Regression + Gradient Boosting, all scikit-learn (rules-only still works with `scoring.mode: rules`). The demo runs each supervised model with default and tuned thresholds to separate the model's effect from the tuning's effect.
4. **Review UI:** static HTML report; an interactive review queue is a possible later extra.
5. **Database:** PostgreSQL in Docker Compose instead of SQLite, so the whole lab starts locally with one command.
