# ai-fraud-check

A small, complete fraud-check lab for a **reward-based user acquisition platform**: users install advertised games, earn rewards for reaching gameplay milestones, and cash those rewards out. Fraudsters attack every step of that flow.

The lab simulates **1000 users** (honest players and six kinds of fraud), runs a **5-layer fraud check** on them, learns from **delayed feedback**, and writes an HTML report that shows what each layer catches, what it misses, and which honest users it hurts.

Everything runs locally with **Docker Compose** (PostgreSQL + a FastAPI service + a one-shot lab container).

See [How it works](#how-it-works) for the architecture and each stage of the check.

## How it works

### Architecture

Everything runs in Docker Compose. One Postgres database holds every simulated world in its own schema (`week1`, `week2`, …). The fraud check is a Python package used both in batch (the `lab` CLI) and in real time (the API and web UI).

```mermaid
flowchart TB
    you["You, in the browser<br/>web UI /ui · Swagger /docs · reports/report.html"]

    subgraph compose["Docker Compose"]
        direction TB
        api["<b>api container</b> · port 9000<br/>FastAPI real-time endpoints<br/>/installs /events /cashouts /users/id/score /labels<br/>+ web UI and /lab endpoints"]
        lab["<b>lab container</b> · make demo<br/>1 simulator → 2 batch check →<br/>3 feedback loop → 4 report"]
        engine{{"<b>fraudcheck package</b><br/>L1–L4 layers + L5 decision engine"}}
        pg[("<b>PostgreSQL 16</b> · port 5433<br/>one schema per world: week1, week2")]
    end

    files[("mounted folders<br/>data/ trained models + tuned thresholds<br/>reports/ HTML report")]

    you --> api
    api --> engine
    lab --> engine
    engine -- "reads activity<br/>never the ground truth" --> pg
    lab -- "writes simulated users + ground truth,<br/>decisions, labels" --> pg
    api -- "writes installs, events,<br/>cashouts, labels" --> pg
    lab -- "writes" --> files
    engine -. "loads models" .-> files
    you -. "opens report" .-> files
```

The ground truth (who is really a fraudster) is written by the simulator only so the report can grade the checks. The checks themselves never read it, just like in production.

### The 5 stages of the fraud check

Every user goes through four independent layers. Each layer looks at one part of the user's journey and returns a score from 0 to 1 plus the reasons. The decision engine (L5) combines them into one action.

```mermaid
flowchart TD
    journey["User journey<br/>ad click → install → gameplay → milestone reward → cashout"]

    journey --> L1 & L2 & L3 & L4

    L1["<b>L1 · Attribution</b><br/>Was the install really caused by the ad?<br/>click-to-install time · click flooding<br/>signed server postback · datacenter IP"]
    L2["<b>L2 · Device & network</b><br/>Real phone? Shared with other accounts?<br/>emulator · rooted · VPN / datacenter IP<br/>accounts per device / IP · linked rings"]
    L3["<b>L3 · Behaviour</b><br/>Does the user play like a human?<br/>level speed vs. population · robotic timing<br/>regular sessions · fast first reward"]
    L4["<b>L4 · Payout & identity</b><br/>Where does the money go?<br/>shared payout account · instant cashout<br/>cashout velocity · account takeover"]

    L1 --> attr{"Attribution decision<br/>pay the ad source?"}
    attr --> acc["accepted / rejected"]

    subgraph L5["L5 · Decision engine"]
        hard{"Hard rules<br/>impossible speed · emulator on datacenter · blacklist"}
        rules["Rule score<br/>noisy-OR of L1×0.3, L2, L3, L4"]
        ml["AI model score<br/>Isolation Forest, Logistic Regression<br/>or Gradient Boosting"]
        blend["Risk score 0–100<br/>rules blended with the model"]
        thr{"Thresholds<br/>defaults shown, or tuned by feedback"}
        hard -- "no match" --> rules --> blend
        ml --> blend --> thr
    end

    L1 & L2 & L3 & L4 --> hard
    hard -- "match" --> block
    thr -- "< 35" --> approve["✅ approve<br/>paid automatically"]
    thr -- "35–60" --> hold["⏸ hold<br/>rewards delayed"]
    thr -- "60–80" --> review["🔍 review<br/>human check, KYC for cashout"]
    thr -- "≥ 80" --> block["⛔ block<br/>cashouts refused"]
```

| Stage | Question it answers | Signals (see `config/rules.yaml`) | Catches |
|---|---|---|---|
| **L1 · Attribution** | Did the ad that got credit really cause the install? | click-to-install under 10 s, click flooding (long wait + many clicks), unsigned postback (HMAC), install from a datacenter IP | click injection, click flooding, faked installs. Its own decision (*accept / reject the attribution*) because often the user is real and only the ad source cheats. |
| **L2 · Device & network** | Is this a real, single person's phone? | emulator, rooted, datacenter or VPN IPs, more than 2 accounts per device, more than 3 per IP (mobile and VPN IPs excluded), rings of linked accounts (union-find over shared devices, IPs, payout accounts) | bot installs, device farms |
| **L3 · Behaviour** | Does the user play like a human? | level speed compared with the population (robust z-score from median and MAD), very even time between levels or sessions (coefficient of variation), first reward too fast, no activity after install | scripted gameplay, bots |
| **L4 · Payout & identity** | Is the money going somewhere suspicious? | payout account shared by 3+ users (2 is weak: families), cashout minutes after a reward on a new account, many cashouts per day, new device + new country + new payout account together | bonus farming, account takeover |
| **L5 · Decision engine** | What do we do with this user? | hard rules first, then a noisy-OR of the layer scores (one weak signal → small score, several → high), blended with an AI model, then thresholds | turns evidence into **approve / hold / review / block**, always with the list of reasons |

### A cashout, step by step

The moment that matters most is the cashout: money leaves the platform. The cashout itself is new evidence (who gets the money, from which device and country, how soon after the reward), so the user is scored again with it.

```mermaid
sequenceDiagram
    actor U as User
    participant API as API /cashouts
    participant DB as PostgreSQL
    participant E as Decision engine (L1–L5)
    participant R as Reviewer

    U->>API: cash out $4.00 to a payout account
    API->>DB: store the cashout + device / IP / country seen
    API->>E: score this user
    E->>DB: read installs, events, devices, IPs, cashouts
    E-->>API: action + risk score + reasons
    alt approve
        API-->>U: paid
    else hold
        API-->>U: pending, paid later
    else review
        API-->>U: identity check (KYC) required
        API->>R: queue for manual review
        R->>DB: label fraud / legit
    else block
        API-->>U: refused, account blocked
    end
```

### The feedback loop: where the AI learns

Rules are written by people and do not change by themselves. The models learn from what happened after the decisions: reviewer verdicts, chargebacks and clawbacks that arrive days later, and a small random audit of approved users (so the labels are not only about users we already flagged).

```mermaid
flowchart LR
    dec["Decisions on week 1"] --> lab["Labels<br/>manual review · chargebacks<br/>clawbacks · 10% audit sample"]
    lab --> train["Train + cross-validate<br/>Logistic Regression<br/>Gradient Boosting"]
    lab --> tune["Tune thresholds per model<br/>weighted by how each label was sampled"]
    train --> models[("data/model_*.joblib")]
    tune --> thr[("data/tuned_thresholds.yaml")]
    models & thr --> next["Check week 2<br/>fraudsters have adapted"]
    next --> dec2["New decisions → new labels"]
    dec2 -.-> lab
```

Without feedback, week 2 catches 75% of fraud. With gradient boosting trained on week-1 labels it catches 93%, with slightly better precision (94% vs. 92%), because it learns combinations that single rules miss (e.g. "payout account shared by two **and** cashout within minutes").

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
| 5 | **Feedback loop** on week 1: simulated reviewers, chargebacks, clawbacks and an audit sample produce labels; **two models** are trained on them (Logistic Regression and Gradient Boosting); thresholds are tuned per model |
| 6 | Checks week 2 with each model, once with the default thresholds and once with the tuned ones |
| 7 | Writes `reports/report.html` comparing all runs |

Typical result on week 2, after the fraudsters adapted (seed 42/43):

| Run (week 2) | AI used | Fraud caught | Precision | Honest users with friction |
|---|---|---|---|---|
| before_feedback | Isolation Forest (no labels) | 75% | 92% | 7 |
| logistic_default_thr | Logistic Regression | 84% | 93% | 8 |
| logistic_tuned_thr | Logistic Regression + tuned thresholds | 85% | 85% | 18 |
| **boosting_default_thr** | **Gradient Boosting** | **93%** | **94%** | **7** |
| boosting_tuned_thr | Gradient Boosting + tuned thresholds | 93% | 87% | 17 |

What this shows:
- Fraudsters adapt and the week-1 checks lose a quarter of the fraud.
- The **models** win most of it back, without hurting more honest users. Gradient boosting catches 13 of the 15 adapted bonus farmers (Logistic Regression: 4). They now share a payout account only in pairs, like a family; the fraud signal is the **combination** "shared by two **and** cashout minutes after the first reward". Trees learn such combinations; a linear model only adds signals up.
- **Threshold tuning** on week-1 labels barely adds recall and more than doubles honest friction. Tuned numbers do not transfer well to a week where attackers behave differently, which is why production systems run new thresholds in shadow mode first.

## Where AI is used

Layers L1–L4 are hand-written rules and statistics (`config/rules.yaml`), so every signal is explainable. Machine learning is used in **L5, the decision engine**, on the features the layers compute:

| Model | Needs labels | Share of the risk score | Scoring mode |
|---|---|---|---|
| Isolation Forest | no | 15% | `anomaly` |
| Logistic Regression | yes (feedback) | 50% | `supervised` |
| Gradient Boosting (scikit-learn `HistGradientBoostingClassifier`) | yes (feedback) | 50% | `boosting` |

`make feedback` prints each model's 5-fold cross-validated ROC AUC / average precision on the labels and its most important features.

## The web UI

`make up` (after `make demo`) and open http://localhost:9000/ui (or `make ui`). You can:

1. **Create an install** with a pattern: honest player, honest on VPN, click injection, click flooding, bot install (emulator + datacenter + unsigned postback), device farm account (same phone as another user), bonus farmer, scripted gameplay. Or set the fields yourself.
2. **Play**: send session + level-up events at a chosen pace. "Timing randomness" 1 is human-like (random gaps), 0 is a script with perfect timing. Reaching level 10 / 25 / 50 pays a reward.
3. **Balance & cashout**: earned, available, pending, paid out, refused. Request a cashout: normal, instant (1 min after a reward), to a shared payout account, or as an account takeover (new device + new country + new payout account). Held cashouts can be paid or refused by you as the reviewer.
4. **Decision**: approve / hold / review / block, the risk score, a bar per layer, and every signal that fired with a plain-English explanation.

The top bar switches the world (`week1`, `week2`) and the scoring mode (rules only, anomaly, logistic, boosting), and shows how many fraudsters are caught and how many honest users get friction. Users created in the UI are stored in the same tables as the simulated ones; `make demo` resets everything.

The UI uses the endpoints under `/lab` (see `/docs`).

## The real-time API

`make up` starts the API at http://localhost:9000/docs (Swagger UI). It works on world `week1` (change with `FRAUD_WORLD=week2 make up`).

Port 9000 or 5433 already used by something else? Pick other host ports: `API_PORT=9001 POSTGRES_PORT=5434 make demo` (then use `localhost:9001`).

```bash
# Score an existing simulated user
curl -s localhost:9000/users/u042-0007/score | jq

# A cashout request goes through the cashout gate
curl -s -X POST localhost:9000/cashouts -H 'content-type: application/json' -d '{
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
make check    WORLD=week3 RUN=try1 MODE=rules  # rules | anomaly | supervised | boosting | auto
make feedback WORLD=week3 RUN=try1             # labels -> train both models -> tune thresholds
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
| `fraudcheck/decision/` | L5: hard rules, ML models (Isolation Forest, Logistic Regression, Gradient Boosting), engine |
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
