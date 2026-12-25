# Lesson 8: From lab to production

What this lab simplifies, and what a production system does instead.

## Architecture
| Lab | Production |
|---|---|
| Reload the world and score everyone on each API call (~1 s) | Streaming feature pipeline (events into a log/queue), online **feature store**, score one user in < 50 ms |
| One process | Real-time path (install, cashout) + batch path (nightly ring detection, retraining) |
| Simple IP table | Commercial IP intelligence (VPN/proxy/datacenter), device attestation APIs, an MMP's fraud module for attribution |
| Simulated KYC | Identity verification provider (document + liveness) |

## Operating it
- **Shadow mode first.** Every new rule or model runs with `shadow: true` (logged, not enforced) for 1-2 weeks. Compare what it would have done before turning it on.
- **Version everything.** Rules config in Git, model artifacts with a version, and the version stored on each decision, so any decision can be replayed and explained.
- **Audit log.** Who changed which threshold, when, and why.
- **Manual review queue** with SLAs, and reviewer decisions fed back as labels.
- **Appeals.** Users who were blocked by mistake need a path back. Their outcomes are valuable labels too.
- **Monitoring.** Alert rate per rule, action mix per traffic source and country, score distribution drift, label delay. A sudden change usually means a new attack, a broken signal, or a bad release.
- **Source management.** Pause or re-weight traffic sources whose rejection rate jumps; share evidence with the network.

## Privacy and fairness
- Store **hashed** identifiers (device IDs, payout accounts), as this lab does.
- Keep only what you need, for as long as you need it, and document it.
- Check false positives by country and device type: cheap Android phones and some countries are often over-flagged by naive rules (shared IPs, rooted phones).

## Metrics that matter
- Fraud caught (recall) and precision **of each action**, not only overall.
- **Honest users with friction**, and how long they wait.
- Money: fraud paid out, fraud stopped, advertiser clawbacks.
- Time to detect a new attack.

## Exercise
Pick one item from this page and sketch how you would add it to the lab. A good first one: store `rules.yaml` `version` and the model file hash on every decision row, then add a report section that compares two rule versions.
