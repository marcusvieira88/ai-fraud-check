# Lesson 1: Threat model

## The business
A rewarded user acquisition (UA) platform sits in the middle of two markets:

- **It sells traffic to advertisers.** Game studios pay per install (CPI) or per engagement (CPE: the user reached level 25, played 3 days, ...).
- **It buys traffic to grow.** It pays ad networks and publishers to bring new users into its own app.
- **It pays users.** Users earn points for playing and cash them out (gift cards, wallets).

Money flows out in three directions, so fraud attacks three places:

| Who cheats | How | Who loses |
|---|---|---|
| Traffic sources (publishers, networks) | click flooding, install hijacking, bot installs | the platform (pays for fake/stolen installs), and then the advertiser |
| Users and farms | emulators, device farms, multi-accounting, scripted gameplay | the platform (pays rewards), then the advertiser (pays for fake engagement) |
| Account thieves | account takeover before a cashout | the real user, then the platform (refunds) |

If the platform does not filter its own traffic, it **resells fraud** to advertisers. Advertisers then claw back the money and lower their bids.

## Why post-install fraud matters most in gaming
In mobile gaming, install fraud is relatively low (around 2%) because one install pays little. Post-install fraud is higher (around 5% overall, 10-13% on some platforms), because CPE rewards pay **more per user** and are paid for **actions the client reports**: easy to script.

That is why this lab has two install-fraud segments but four post-install ones.

## The simulated population
See `config/simulation.yaml`:

| Segment | Size | Main layer |
|---|---|---|
| honest | 880 | (none: must not be hurt) |
| attribution_fraud | 20 | L1 |
| bot_install | 10 | L1 + L2 |
| device_farm | 40 | L2 |
| scripted_gameplay | 30 | L3 |
| bonus_farmer | 15 | L4 |
| account_takeover | 5 | L4 |

The honest population contains **look-alikes on purpose**: VPN users, families sharing a payout account, travellers, people with two phones, fast players, rooted phones. A fraud check that ignores them looks great on fraud and terrible on customer support.

## Exercise
1. Run `make demo` and open the report.
2. Find the "Outcome per segment" table of `week1 / rules_only`. Which segment is caught by which action?
3. Run `make psql`, then:
   ```sql
   SET search_path TO week1;
   SELECT segment, count(*) FROM ground_truth GROUP BY 1;
   SELECT g.segment, count(c.*), round(sum(c.amount)::numeric, 2)
   FROM ground_truth g LEFT JOIN cashouts c USING (user_id) GROUP BY 1;
   ```
   Which segment would cost the most money if it were not stopped?
