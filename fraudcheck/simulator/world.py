"""Simulated world: 1000 users of a rewarded user-acquisition platform.

Flow of one user:
    ad click(s) -> install (credited to a traffic source) -> play sessions
    -> level ups -> milestone rewards -> cashout to a payout account

Each fraud segment changes only the part of the flow it attacks, so each one is
mostly visible to one layer of the fraud check. The true segment is written to the
`ground_truth` table, which the checks never read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from fraudcheck.common import hash_id, sign_postback

COUNTRIES = ["US", "CA", "GB", "DE", "BR", "FR", "AU"]
COUNTRY_WEIGHTS = [0.40, 0.10, 0.12, 0.12, 0.12, 0.08, 0.06]
MODELS = ["Pixel 8", "Galaxy S23", "Galaxy A54", "iPhone 14", "iPhone 15", "Redmi Note 12", "Moto G84"]
EMULATOR_MODELS = ["sdk_gphone64_x86_64", "Android SDK built for x86"]
HONEST_SOURCES = ["src-01", "src-02", "src-03", "src-04", "src-05"]
MAX_LEVEL = 60
MIN_CASHOUT = 0.50


@dataclass
class Player:
    user_id: str
    segment: str
    country: str
    install_ts: datetime | None = None
    devices: list[str] = field(default_factory=list)
    ip: str | None = None             # home IP; None = mobile (changes every session)
    payout_account: str | None = None
    balance: float = 0.0
    level: int = 0
    milestone_times: list[datetime] = field(default_factory=list)


class World:
    def __init__(self, config: dict, seed: int | None = None):
        self.cfg = config
        self.seed = int(seed if seed is not None else config["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.start = datetime.fromisoformat(config["start"])
        self.end = self.start + timedelta(days=int(config["days"]))
        self.milestones = sorted(config["milestones"], key=lambda m: m["level"])
        self.secret = config["postback_secret"]
        self.adapt: dict = {}  # filled by build(adapted=True)
        self.rows: dict[str, list[tuple]] = {
            t: [] for t in ["users", "ips", "devices", "sightings", "clicks", "installs", "events", "cashouts", "ground_truth"]
        }
        self._n = {"ip": 0, "device": 0, "click": 0, "cashout": 0, "payout": 0}
        self._ip_kind: dict[str, str] = {}
        # Shared IP pools.
        self.mobile_pool = {c: [self.new_ip("mobile", c) for _ in range(6)] for c in COUNTRIES}
        self.vpn_pool = [self.new_ip("vpn", "NL") for _ in range(12)]
        self.datacenter_pool = [self.new_ip("datacenter", "US") for _ in range(8)]

    # ------------------------------------------------------------------ helpers
    def r(self, a: float, b: float) -> float:
        return float(self.rng.uniform(a, b))

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def new_ip(self, kind: str, country: str) -> str:
        self._n["ip"] += 1
        n = self._n["ip"] + self.seed * 10_000
        ip = f"{(n >> 16) % 200 + 11}.{(n >> 8) % 256}.{n % 256}.{self.rng.integers(1, 254)}"
        asn = {"datacenter": "AS-CLOUD", "vpn": "AS-VPN"}.get(kind, f"AS-ISP-{country}")
        self.rows["ips"].append((ip, kind, asn, country))
        self._ip_kind[ip] = kind
        return ip

    def new_device(self, emulator: bool = False, rooted: bool = False) -> str:
        self._n["device"] += 1
        device_id = hash_id(f"device-{self.seed}-{self._n['device']}")
        model = str(self.rng.choice(EMULATOR_MODELS if emulator else MODELS))
        os_version = f"{int(self.rng.integers(12, 16))}.0"
        self.rows["devices"].append((device_id, model, os_version, int(emulator), int(rooted)))
        return device_id

    def new_payout_account(self) -> str:
        self._n["payout"] += 1
        return hash_id(f"payout-{self.seed}-{self._n['payout']}")

    def session_ip(self, p: Player) -> str:
        return p.ip if p.ip else str(self.rng.choice(self.mobile_pool[p.country]))

    @staticmethod
    def iso(ts: datetime) -> str:
        return ts.isoformat(timespec="seconds")

    # ------------------------------------------------------------- flow pieces
    def add_user(self, p: Player) -> None:
        self.rows["users"].append((p.user_id, self.iso(p.install_ts), p.country))
        self.rows["ground_truth"].append((p.user_id, p.segment))

    def install(self, p: Player, ctit_s: float, source: str, extra_clicks: int = 0,
                flood_window_s: float = 0.0, signed: bool = True, ip: str | None = None) -> None:
        """Clicks + install. `extra_clicks` are spam clicks from the same device."""
        p.install_ts = self.start + timedelta(seconds=self.r(0, 3 * 86400))
        device = p.devices[0]
        ip = ip or self.session_ip(p)
        click_ts = p.install_ts - timedelta(seconds=ctit_s)
        campaign = str(self.rng.choice(["puzzle-cpi", "rpg-cpe", "casual-cpe"]))
        self._click(device, ip, campaign, source, click_ts)
        for _ in range(extra_clicks):
            spread = flood_window_s or max(ctit_s, 60.0)
            self._click(device, ip, campaign, source, p.install_ts - timedelta(seconds=self.r(1, spread)))
        install_iso = self.iso(p.install_ts)
        signature = sign_postback(self.secret, p.user_id, device, install_iso) if signed else None
        self.rows["installs"].append(
            (p.user_id, device, ip, campaign, source, self.iso(click_ts), install_iso, signature)
        )
        self.rows["sightings"].append((p.user_id, device, ip, self._ip_country(ip, p), install_iso))

    def _click(self, device, ip, campaign, source, ts) -> None:
        self._n["click"] += 1
        self.rows["clicks"].append((f"c{self.seed}-{self._n['click']}", device, ip, campaign, source, self.iso(ts)))

    def _ip_country(self, ip: str, p: Player) -> str:
        kind = self._ip_kind.get(ip)
        if kind == "vpn":
            return "NL"
        if kind == "datacenter":
            return "US"
        return p.country

    def event(self, p: Player, ts: datetime, type_: str, value: float = 0.0) -> None:
        self.rows["events"].append((p.user_id, self.iso(ts), type_, float(value)))

    def play_session(self, p: Player, start: datetime, minutes: float, gap_fn, device: str | None = None,
                     ip: str | None = None) -> datetime:
        """One play session. `gap_fn(level)` returns seconds until the next level up."""
        device = device or p.devices[0]
        ip = ip or self.session_ip(p)
        self.rows["sightings"].append((p.user_id, device, ip, self._ip_country(ip, p), self.iso(start)))
        self.event(p, start, "session_start")
        t = start
        end = start + timedelta(minutes=minutes)
        while p.level < MAX_LEVEL:
            nxt = t + timedelta(seconds=gap_fn(p.level))
            if nxt > end or nxt > self.end:
                break
            t = nxt
            p.level += 1
            self.event(p, t, "level_up", p.level)
            for m in self.milestones:
                if m["level"] == p.level:
                    p.balance += m["reward"]
                    p.milestone_times.append(t)
                    self.event(p, t, "milestone", m["reward"])
        t = min(end, self.end)
        self.event(p, t, "session_end")
        return t

    def cashout(self, p: Player, ts: datetime, device: str | None = None, ip: str | None = None,
                country: str | None = None, payout_account: str | None = None) -> None:
        if p.balance < MIN_CASHOUT or ts > self.end:
            return
        self._n["cashout"] += 1
        device = device or p.devices[0]
        ip = ip or self.session_ip(p)
        self.rows["cashouts"].append((
            f"co{self.seed}-{self._n['cashout']}", p.user_id, self.iso(ts), round(p.balance, 2),
            payout_account or p.payout_account, device, ip, country or self._ip_country(ip, p),
        ))
        p.balance = 0.0

    # ----------------------------------------------------------- human play
    def human_gap(self, base_s: float):
        """Humans: random (exponential) gaps that grow with level difficulty."""
        return lambda level: float(self.rng.exponential(base_s * (1 + level / 15)))

    def human_life(self, p: Player, base_gap_s: float = 240, engagement: float | None = None,
                   cashout_prob: float = 0.55, until: datetime | None = None,
                   second_device: str | None = None) -> None:
        """Typical player: plays some days, churns, sometimes cashes out."""
        until = until or self.end
        engagement = engagement if engagement is not None else float(self.rng.lognormal(0, 0.5))
        lifetime_days = int(self.rng.geometric(0.18))
        if self.chance(0.08):
            lifetime_days = 0  # installed, never played (common)
        day = p.install_ts.replace(hour=0, minute=0, second=0)
        last_end = p.install_ts
        for d in range(lifetime_days + 1):
            if not self.chance(min(0.95, 0.55 * engagement + 0.2)) and d > 0:
                continue
            n_sessions = 1 + int(self.rng.poisson(0.6 * engagement))
            for _ in range(n_sessions):
                start = day + timedelta(days=d, hours=self.r(7, 23.5))
                if start <= last_end:
                    start = last_end + timedelta(minutes=self.r(20, 240))
                if start >= until:
                    break
                minutes = float(self.rng.lognormal(np.log(18), 0.6))
                use_second = second_device is not None and self.chance(0.4)
                last_end = self.play_session(p, start, minutes, self.human_gap(base_gap_s),
                                             device=second_device if use_second else None)
                if p.balance >= 2.0 and self.chance(0.25 * cashout_prob * 2):
                    self.cashout(p, last_end + timedelta(hours=float(self.rng.lognormal(1.5, 1.0))))
        if p.balance >= 1.0 and self.chance(cashout_prob):
            self.cashout(p, min(until, last_end + timedelta(hours=float(self.rng.lognormal(2.5, 1.0)))))

    # ------------------------------------------------------------- segments
    def make_honest(self, p: Player, noise: dict) -> None:
        p.devices = [self.new_device(rooted=self.chance(noise["rooted_share"]))]
        if p.ip:
            pass  # household: home IP already set
        elif self.chance(noise["vpn_share"]):
            p.ip = str(self.rng.choice(self.vpn_pool))
        elif self.chance(0.6):
            p.ip = self.new_ip("residential", p.country)
        # else: mobile data, IP changes every session (shared carrier IPs)
        p.payout_account = p.payout_account or self.new_payout_account()
        ctit = float(self.rng.lognormal(np.log(150), 1.1))  # median ~2.5 min
        self.install(p, ctit, str(self.rng.choice(HONEST_SOURCES)), extra_clicks=int(self.rng.integers(0, 3)))
        second = self.new_device() if self.chance(noise["second_device_share"]) else None
        if second:
            p.devices.append(second)
        power = self.chance(noise["power_player_share"])
        self.human_life(p, base_gap_s=110 if power else 240, engagement=2.5 if power else None,
                        second_device=second)
        if self.chance(noise["traveller_share"]) and p.balance + 1 >= MIN_CASHOUT:
            # Same phone, same payout account, but abroad: must NOT look like account takeover.
            p.balance += 1.0
            abroad = str(self.rng.choice([c for c in COUNTRIES if c != p.country]))
            ip = self.new_ip("mobile", abroad)
            ts = self.end - timedelta(hours=self.r(2, 48))
            self.rows["sightings"].append((p.user_id, p.devices[0], ip, abroad, self.iso(ts)))
            self.cashout(p, ts + timedelta(minutes=30), ip=ip, country=abroad)

    def make_attribution_fraud(self, p: Player, i: int) -> None:
        """The user is real, but a fraudulent source steals the install credit.

        Even i: click flooding (many spam clicks, long CTIT).
        Odd i : install hijacking / click injection (click fired seconds before the install finishes).
        """
        p.devices = [self.new_device()]
        p.ip = self.new_ip("residential", p.country)
        p.payout_account = self.new_payout_account()
        if i % 2 == 0:
            ctit = self.r(26 * 3600, 6 * 86400)
            self.install(p, ctit, "src-07", extra_clicks=int(self.rng.integers(60, 400)), flood_window_s=7 * 86400)
        else:
            self.install(p, self.r(1, 8), "src-08", extra_clicks=int(self.rng.integers(0, 2)))
        self.human_life(p)

    def make_bot_install(self, p: Player) -> None:
        """Emulators on cloud servers; the install postback is faked from the client."""
        p.devices = [self.new_device(emulator=True, rooted=self.chance(0.5))]
        p.ip = str(self.rng.choice(self.datacenter_pool))
        p.payout_account = self.new_payout_account()
        self.install(p, self.r(25, 40), "src-06", extra_clicks=int(self.rng.integers(5, 30)),
                     signed=self.chance(0.2))
        if self.chance(0.5):  # one short, robotic session
            self.play_session(p, p.install_ts + timedelta(seconds=30), 5, lambda lvl: 30.0)

    def make_device_farm(self, players: list[Player], evasive_share: float) -> None:
        """One operator, many accounts, a few (often rooted or emulated) phones."""
        farm_devices = [self.new_device(emulator=i < 2, rooted=i < 5) for i in range(7)]
        farm_ips = self.rng.choice(self.vpn_pool, size=3, replace=False).tolist()
        farm_payouts = [self.new_payout_account() for _ in range(6)]
        for i, p in enumerate(players):
            p.devices = [farm_devices[i % len(farm_devices)]]
            evasive = self.chance(evasive_share)
            if evasive:  # residential proxy + own payout account
                p.ip = self.new_ip("residential", p.country)
                p.payout_account = self.new_payout_account()
            else:
                p.ip = farm_ips[i % len(farm_ips)]
                p.payout_account = farm_payouts[i % len(farm_payouts)]
            self.install(p, float(self.rng.lognormal(np.log(150), 0.8)), str(self.rng.choice(HONEST_SOURCES)))
            # Humans grinding many phones: human-like timing, high engagement.
            t = p.install_ts + timedelta(minutes=self.r(1, 30))
            while t < self.end and p.level < 26:
                t = self.play_session(p, t, self.r(30, 70), self.human_gap(200)) + timedelta(hours=self.r(3, 12))
                if p.balance >= 1.5:
                    self.cashout(p, t - timedelta(hours=self.r(2.5, 3)))

    def make_scripted(self, p: Player, jitter: bool) -> None:
        """Automation that farms gameplay milestones on a real phone."""
        p.devices = [self.new_device(rooted=self.chance(0.3))]
        p.ip = self.new_ip("residential", p.country) if self.chance(0.7) else None
        p.payout_account = self.new_payout_account()
        self.install(p, float(self.rng.lognormal(np.log(150), 0.8)), str(self.rng.choice(HONEST_SOURCES)))
        base = self.r(8, 30) * float(self.adapt.get("scripted_slowdown", 1.0))
        if jitter:
            gap = lambda level: base * (1 + level / 15) * self.r(0.3, 1.7)  # noqa: E731
        else:
            gap = lambda level: base * (1 + level / 15) * self.r(0.97, 1.03)  # noqa: E731
        period_h = self.r(3, 6)
        t = p.install_ts + timedelta(minutes=5)
        while t < self.end and p.level < MAX_LEVEL:
            end = self.play_session(p, t, 60 if not jitter else self.r(35, 80), gap)
            if p.balance >= MIN_CASHOUT:
                self.cashout(p, end + timedelta(minutes=self.r(1, 5)))
            shift = self.r(-1.5, 1.5) if jitter else self.r(-0.03, 0.03)
            t = t + timedelta(hours=period_h + shift)

    def make_bonus_farmers(self, players: list[Player]) -> None:
        """Several 'new users' that grab the first reward and cash out to the same account."""
        per_payout = int(self.adapt.get("bonus_accounts_per_payout", 5))
        payouts = [self.new_payout_account() for _ in range(max(1, len(players) // per_payout))]
        for i, p in enumerate(players):
            p.devices = [self.new_device()]
            p.ip = self.new_ip("residential", p.country) if self.chance(0.6) else None
            p.payout_account = payouts[i % len(payouts)]
            self.install(p, float(self.rng.lognormal(np.log(150), 0.8)), str(self.rng.choice(HONEST_SOURCES)))
            end = self.play_session(p, p.install_ts + timedelta(minutes=2), 90, self.human_gap(150))
            if p.level < 10:
                end = self.play_session(p, end + timedelta(minutes=30), 90, self.human_gap(150))
            self.cashout(p, end + timedelta(minutes=self.r(1, 8)))

    def make_account_takeover(self, p: Player) -> None:
        """A normal player whose account is taken over just before a cashout."""
        p.devices = [self.new_device()]
        p.ip = self.new_ip("residential", p.country)
        p.payout_account = self.new_payout_account()
        self.install(p, float(self.rng.lognormal(np.log(150), 1.0)), str(self.rng.choice(HONEST_SOURCES)))
        takeover = self.end - timedelta(days=self.r(1, 3))
        self.human_life(p, engagement=2.0, cashout_prob=0.0, until=takeover)
        p.balance = max(p.balance, 2.0)  # the attacker waits until there is something to steal
        attacker_device = self.new_device()
        if self.adapt.get("takeover_same_country"):
            attacker_country = p.country  # residential proxy in the victim's country
        else:
            attacker_country = str(self.rng.choice([c for c in COUNTRIES if c != p.country]))
        attacker_ip = self.new_ip("residential", attacker_country)
        self.rows["sightings"].append((p.user_id, attacker_device, attacker_ip, attacker_country, self.iso(takeover)))
        self.cashout(p, takeover + timedelta(minutes=self.r(5, 50)), device=attacker_device, ip=attacker_ip,
                     country=attacker_country, payout_account=self.new_payout_account())

    # ----------------------------------------------------------------- build
    def build(self, adapted: bool = False) -> dict[str, list[tuple]]:
        seg_sizes: dict = self.cfg["segments"]
        noise = self.cfg["honest_noise"]
        evasion = dict(self.cfg["evasion"])
        if adapted:  # fraudsters learned from last week's bans
            self.adapt = dict(self.cfg.get("adapted", {}))
            evasion["scripted_jitter_share"] = self.adapt.get("scripted_jitter_share", 1.0)
            evasion["farm_residential_share"] = self.adapt.get("farm_residential_share", 0.7)

        segments = [s for s, n in seg_sizes.items() for _ in range(int(n))]
        self.rng.shuffle(segments)  # user ids say nothing about the segment
        players = [
            Player(user_id=f"u{self.seed:03d}-{i:04d}", segment=s,
                   country=str(self.rng.choice(COUNTRIES, p=COUNTRY_WEIGHTS)))
            for i, s in enumerate(segments)
        ]
        by_seg: dict[str, list[Player]] = {}
        for p in players:
            by_seg.setdefault(p.segment, []).append(p)

        # Families: two honest users on one home IP sharing one payout account.
        honest = by_seg.get("honest", [])
        for k in range(int(noise["household_pairs"])):
            if 2 * k + 1 >= len(honest):
                break
            a, b = honest[2 * k], honest[2 * k + 1]
            b.country = a.country
            a.payout_account = b.payout_account = self.new_payout_account()
            a.ip = b.ip = self.new_ip("residential", a.country)

        for p in honest:
            self.make_honest(p, noise)
        for i, p in enumerate(by_seg.get("attribution_fraud", [])):
            self.make_attribution_fraud(p, i)
        for p in by_seg.get("bot_install", []):
            self.make_bot_install(p)
        self.make_device_farm(by_seg.get("device_farm", []), evasion["farm_residential_share"])
        for p in by_seg.get("scripted_gameplay", []):
            self.make_scripted(p, jitter=self.chance(evasion["scripted_jitter_share"]))
        self.make_bonus_farmers(by_seg.get("bonus_farmer", []))
        for p in by_seg.get("account_takeover", []):
            self.make_account_takeover(p)

        for p in players:
            self.add_user(p)
        return self.rows
