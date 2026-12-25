# Lesson 2: Attribution fraud (L1)

Code: `fraudcheck/layers/attribution.py`

## The problem
An attribution system (in production: a Mobile Measurement Partner, MMP) decides which click "caused" an install, and that source gets paid. Cheating sources try to get credit for installs they did not cause.

| Attack | What it looks like | Signal |
|---|---|---|
| **Click flooding** | Source fires thousands of fake clicks hoping one is the "last click" before an organic install | very long click-to-install time (CTIT), huge click count per device |
| **Install hijacking / click injection** | Malware on the phone sees an app being installed and fires a click a few seconds before the first open | CTIT of a few seconds (too short to download a game) |
| **Bot installs / SDK spoofing** | Fake installs reported from a server or emulator, no real phone | no valid server-to-server (S2S) postback, datacenter IP |

## Signed S2S postbacks
The simulated game server signs each install with an HMAC: `HMAC(secret, user_id|device_id|install_ts)`. The check recomputes it (`verify_postback` in `fraudcheck/common.py`). A client can send any event it likes, but it cannot produce a valid signature without the server secret.

## Two different decisions
Click flooding usually steals credit for a **real** user. Banning that user would be wrong: the source cheated, not the user. So the engine has two outputs:

- `attribution`: `accepted` / `rejected`, driven by L1 (do we pay the source?)
- `action`: the user decision, where L1 only counts 30% (`scoring.attribution_weight_in_user_score`).

In the report, `attribution_fraud` users count as "caught" when the attribution is rejected, even if the user is approved.

## Exercises
1. **Threshold trade-off.** In `config/rules.yaml` set `ctit_too_short.seconds_below: 30`. Run `make check RUN=ctit30 MODE=rules` and `make report`. How many honest users now have a rejected attribution? (Honest CTIT has a long tail on both sides.)
2. **Per-source view.** Fraud comes from sources, so look at sources:
   ```sql
   SET search_path TO week1;
   SELECT i.source, count(*) installs,
          sum((d.attribution = 'rejected')::int) rejected
   FROM installs i JOIN decisions d USING (user_id)
   WHERE d.run = 'rules_only' GROUP BY 1 ORDER BY 3 DESC;
   ```
   In production you pause a source when its rejection rate jumps. Which sources would you pause?
3. Remove `unsigned_postback` from the config. Which segment gets through? (Bots: they still trip L2.)
