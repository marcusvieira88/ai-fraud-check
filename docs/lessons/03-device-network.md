# Lesson 3: Devices and networks (L2)

Code: `fraudcheck/layers/device_network.py`

## The problem
Rewarded platforms attract **farms**: one person with many phones (or emulators), each running several accounts, often rooted and behind VPNs.

## Signals
| Signal | Why | Trap |
|---|---|---|
| Emulator / rooted | farms and bots automate on them | some real users root their phones |
| Datacenter IP | real people are not on cloud servers | none in practice: strong |
| VPN IP | hides location | many honest privacy-minded users |
| Accounts per device | one phone, many accounts | a shared family tablet (2 accounts) |
| Accounts per IP | one home/proxy, many accounts | **mobile carrier and VPN exit IPs** are shared by thousands of strangers: they are ignored |
| Linked ring | accounts connected by device, IP or payout account | families form small rings (size 2) |

## The identity graph
`ring_sizes()` builds a graph: users, devices, IPs and payout accounts are nodes; each sighting or cashout adds an edge. **Union-find** groups connected nodes. A big group of accounts linked through a few devices is a farm, even when each account alone looks normal.

This is the same idea production systems implement with graph databases or connected-component jobs.

## Exercises
1. In `device_network.py`, remove `"vpn"` from `SHARED_BY_DESIGN`. Run a check and report. How many honest VPN users are now in a "ring"? (This was the biggest false-positive source while building this lab.)
2. Look at a farm in SQL:
   ```sql
   SET search_path TO week1;
   SELECT s.device_id, count(DISTINCT s.user_id) accounts, max(d.is_rooted) rooted, max(d.is_emulator) emu
   FROM sightings s JOIN devices d USING (device_id)
   GROUP BY 1 HAVING count(DISTINCT s.user_id) > 2 ORDER BY 2 DESC;
   ```
3. Week 2 farms moved to residential proxies. Compare the L2 row for `device_farm` in week1 vs week2 in the report. Which signal still catches them? (Accounts per device: changing IPs is cheap, buying more phones is not.)
