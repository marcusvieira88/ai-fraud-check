# Lesson 7: Feedback loops

Code: `fraudcheck/feedback/loop.py`

## Labels arrive late and biased
At decision time nobody knows the truth. It shows up later:

| Source | Who gets labeled | Delay in reality |
|---|---|---|
| manual review (+ KYC) | users we flagged | hours to days |
| chargeback | approved fraud that cashed out | weeks |
| advertiser clawback | approved fake installs / engagement | weeks to a month |
| audit sample | a random 10% of approved users | days |

Without the audit sample, you only label what you already flag, and the model learns to agree with your rules: a **feedback loop in the bad sense**.

## What `make feedback` does
1. Simulates the outside world above (reviewers are 95% accurate; 60% of missed fraud is eventually discovered).
2. Trains a Logistic Regression on all labeled users.
3. Tunes thresholds on labeled users with **inverse propensity weighting**: each audit-sample label counts for 10 users, because it represents the 90% of approved users who were not sampled. Without the weights, the honest users are underrepresented and every threshold looks more precise than it is.
4. Writes `data/model.joblib` and `data/tuned_thresholds.yaml`. Delete them (`python -m fraudcheck reset-learning`) to go back.

## The adaptive adversary
Week 2 fraudsters changed tactics. Compare `before_feedback` and `after_feedback`:
- recall goes up, because the model has learned combinations of weak signals,
- **honest friction also goes up**, because the tuned thresholds are lower.

Is the trade worth it? That is a business decision: cost of an honest user put on hold vs. cost of a fraud payout plus the advertiser's trust.

## Exercises
1. Set `AUDIT_SAMPLE_RATE = 0.0` in `loop.py` and rerun `make demo`. What happens to the tuned thresholds and to honest friction?
2. Set `LATE_DISCOVERY_RATE = 0.2` (most missed fraud is never discovered). How much worse is `after_feedback`?
3. Train on week 2 labels too (`make feedback WORLD=week2 RUN=after_feedback`), then simulate a week 3 with `ADAPTED=1` and compare.
