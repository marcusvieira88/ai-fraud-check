# Lesson 5: The cashout gate (L4)

Code: `fraudcheck/layers/payout_identity.py`

## Why this layer matters most
Every fraud ends in a cashout. Install and gameplay checks can be fooled, but the money has to go to an **account the fraudster controls**. That is a strong anchor. It is also where friction is acceptable: a user waiting one day for a gift card is much better than a user blocked at sign-up.

## Signals
| Signal | Catches | Honest look-alike |
|---|---|---|
| Payout account shared by 3+ users | bonus farming, multi-accounting | none common |
| Payout account shared by 2 | | families (weak signal: 0.10) |
| New account cashes out minutes after its first reward | bonus farmers | eager new users |
| Many cashouts per day | scripts | none common |
| New device + new country + new payout account just before cashout | account takeover | a traveller has only "new country" |

## KYC as a graduated action
When a cashout lands in `review`, the API returns `"kyc_required": true`. In production that triggers an identity / liveness check (selfie + document). It stops synthetic identities and most farms, at the cost of friction, so you only use it on risky cashouts.

## Exercises
1. Find the takeover cases:
   ```sql
   SET search_path TO week1;
   SELECT c.user_id, c.ts, c.country, u.country home, c.amount
   FROM cashouts c JOIN users u USING (user_id) WHERE c.country <> u.country;
   ```
   Which rows are takeovers and which are travellers?
2. In week 2, attackers use a proxy in the victim's country, so "new country" no longer fires. Look at what `account_takeover` users get in `week2 / before_feedback`. Design a replacement rule: for example "new device + new payout account + cashout of the whole balance within 1 hour of the first sighting".
3. Call the API with a cashout from a new device and country for an honest user (see README) and read the `reasons`.
