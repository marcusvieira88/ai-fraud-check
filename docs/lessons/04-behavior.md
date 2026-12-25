# Lesson 4: Behavior (L3)

Code: `fraudcheck/layers/behavior.py`

## The problem
An install does not prove a real player. When rewards are paid for **reaching milestones**, scripts play the game for the fraudster.

## Signals
- **Level speed vs. the population**, as a *robust* z-score: `(x - median) / (1.4826 * MAD)`. Median and MAD barely move when a few extreme values (the bots) are present; mean and standard deviation would.
- **Timing regularity**: coefficient of variation (CV = std / mean) of the gaps between level ups. Humans: about 1. Simple bots: about 0.03.
- **Session regularity**: a session every 4 hours exactly.
- **Fast first milestone**: very little play time before the first reward.
- **No activity after install**: weak; many real users never open the app.

## Evasion
Week 2 bots add random delays (CV goes up) and play 3x slower (level speed gets closer to a fast human). Look at the `scripted_gameplay` row of `week2 / before_feedback`: what is left to catch them?

This is the normal cycle: every simple rule can be beaten once the attacker knows it. Rules that measure **what the attacker wants** (rewards per hour of real play, cashout patterns) are harder to beat than rules that measure **how** they do it (exact timing).

## Exercises
1. In `config/simulation.yaml`, set `evasion.scripted_jitter_share: 1.0`, then `make simulate WORLD=jitter && make check WORLD=jitter RUN=r MODE=rules && make report WORLDS=jitter`. How much does recall for `scripted_gameplay` drop?
2. Lower `level_speed_outlier.robust_z_above` from 6 to 3. What happens to honest power players?
3. **Write a new signal** in shadow mode: add `rewards_per_play_hour: {weight: 0.4, shadow: true, above: 3.0}` to `rules.yaml` and implement it in `behavior.evaluate`. Shadow signals show up in the reasons with "(shadow)" but do not change the score. Check in the report whether it would have helped before you enforce it.
