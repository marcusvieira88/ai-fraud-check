# Lesson 6: Decisioning (L5)

Code: `fraudcheck/decision/engine.py`, `rules.py`, `model.py`

## Order of evaluation
1. **Hard rules** (`hard_rules` in `rules.yaml`): blacklists, impossible level speed, emulator on a datacenter IP. Fixed answer: `block`, score 100.
2. **Rule score**: noisy-OR of the layer scores, `1 - (1 - 0.3*L1)(1 - L2)(1 - L3)(1 - L4)`.
3. **ML score**, depending on `scoring.mode`:
   - `rules`: none.
   - `anomaly`: 15% Isolation Forest. Needs no labels; finds "unusual", which is not always "fraud".
   - `supervised`: 50% Logistic Regression trained on feedback labels.
   - `boosting`: 50% Gradient Boosting trained on the same labels.
   - `auto`: the best trained model available, else `anomaly`.
4. **Thresholds** turn the 0..100 score into an action: `approve` < hold (35) < review (60) < block (80).

## Graduated actions
| Action | User experience | Use when |
|---|---|---|
| approve | nothing | low risk |
| hold | rewards accrue but payout waits (shadow throttle) | mild doubt; most honest false positives end here |
| review | human review, KYC at cashout | strong doubt |
| block | account frozen | near-certain |

A binary allow/block system forces you to choose between letting fraud through and hurting honest users. Graduated actions let you spend friction where it is cheap.

## Explainability
Every decision stores `reasons`, such as `L2:accounts_per_device (6 accounts)`. Reviewers need them, users who appeal need them, and you need them to debug a bad rule. ML scores are explained by their top feature weights (printed by `make feedback`).

## Linear model vs. trees
| | Logistic Regression | Gradient Boosting |
|---|---|---|
| How it works | one weight per feature, added up | many shallow decision trees, each fixing the previous ones' errors |
| Learns "A only matters together with B" | no | yes |
| Learns cut-offs ("< 15 minutes") on skewed numbers | poorly | yes |
| Explanation | its weights | permutation importance (how much worse it gets when a feature is shuffled) |
| Risk with few labels | low | overfitting: keep trees shallow, check cross-validation |

`tests/test_models.py` shows the difference on a small synthetic case: fraud = "payout shared by two" AND "cashout < 15 minutes after the reward". Logistic Regression reaches about 70% accuracy, boosting 100%.

In this lab the boosting importances look small for most features. That is normal when features are redundant (the layer scores already summarize the raw features): shuffling one of them hurts little because another carries the same information.

## Exercises
1. Compare `rules_only` and `rules_plus_anomaly` for week 1 in the report. Did the anomaly model add anything? (With good rules, often very little: unusual is not fraud.)
2. Change `thresholds.hold` to 20. Count honest users with friction. Then set it to 50.
3. Compare `logistic_default_thr` and `boosting_default_thr` in the "Caught per segment" table of week 2. Which segment makes the difference, and why can a linear model not catch it?
4. Make the boosting model bigger in `fraudcheck/decision/model.py` (`max_depth=8`, `min_samples_leaf=1`). Does the cross-validated score printed by `make feedback` go up or down? Does week 2 get better?
5. Add a payout account of a known farm to `hard_rules.blacklist.payout_accounts` and run a check. Note: blacklists only help against **reused** identifiers.
