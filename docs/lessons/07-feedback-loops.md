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
2. Trains **two** models on all labeled users: Logistic Regression and Gradient Boosting, and prints their 5-fold cross-validated scores.
3. Tunes thresholds, separately for each model, on labeled users with **inverse propensity weighting**: each audit-sample label counts for 10 users, because it represents the 90% of approved users who were not sampled. Without the weights, the honest users are underrepresented and every threshold looks more precise than it is.
4. Writes `data/model_logistic.joblib`, `data/model_boosting.joblib` and `data/tuned_thresholds.yaml`. Delete them (`python -m fraudcheck reset-learning`) to go back.

## The adaptive adversary
Week 2 fraudsters changed tactics. The demo runs each model twice on week 2, so you can separate two effects:

| Change | Effect on week 2 |
|---|---|
| model only (`*_default_thr` vs `before_feedback`) | recall 75% → 84% (logistic) or 93% (boosting), honest friction unchanged |
| + tuned thresholds (`*_tuned_thr`) | about +1 point of recall, honest friction **more than doubles** |

The models learned combinations of weak signals that generalize to the new tactics. The thresholds were tuned on week-1 behavior and do not transfer. Is a little more recall worth 10 more honest users on hold? That is a business decision: the cost of an honest user put on hold vs. the cost of a fraud payout plus the advertiser's trust. Lesson: measure the model and the thresholds separately, and run new thresholds in shadow mode before enforcing them.

## Exercises
1. Set `AUDIT_SAMPLE_RATE = 0.0` in `loop.py` and rerun `make demo`. What happens to the tuned thresholds and to honest friction?
2. Set `LATE_DISCOVERY_RATE = 0.2` (most missed fraud is never discovered). How much worse are the `*_default_thr` runs?
3. Train on week 2 labels too (`make feedback WORLD=week2 RUN=boosting_default_thr`), then simulate a week 3 with `ADAPTED=1` and compare.
