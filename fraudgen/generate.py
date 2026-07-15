"""Synthetic transaction streams with planted fraud typologies (v3).

v3 replaces the i.i.d. fixed-length windows of v2 with **continuous per-customer
event streams** over a multi-month timeline, generated latent-first:

* a latent world (customers, Zipf merchants, habits, subscriptions, travel
  episodes, device upgrades, shopping sessions) emits legitimate events;
* fraud **campaigns** are planned globally and applied as **removable overlays**
  (injected events, relabeled events, suppression masks) on top of the legit
  streams — so ``Dataset.resimulate(cid, campaigns=False, ...)`` produces the
  noise-matched counterfactual stream;
* every random draw is keyed per ``(seed, customer, process)`` with positionally
  consumed pre-drawn arrays, so toggling one latent (travel, device upgrade,
  campaign) leaves every other draw untouched;
* concepts are evaluated per event from an explicit running state over the
  customer's full history, and every "strong" concept has a legitimate twin
  pathway (CVV typos, AVS mismatches after moves, 3-DS friction, magstripe
  fallback terminals, border-town hops, guest checkouts) so that **no feature or
  concept is a deterministic fraud giveaway**;
* labels carry chargeback delay, censoring, and noise (``label_true`` vs
  ``label_reported`` + ``report_day``).

Units: ``ts`` is days from window start; ``dt`` is hours since the customer's
previous event (first event: capped at 168h); ``hour`` is derived from ``ts``.
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .rng import key_rng
from .world import (ARCHETYPES, AVS, CHANNELS, CVV, DECLINE, ENTRY, FENCEABLE,
                    MCC, MCC_AMOUNT, N_COUNTRIES, TDS, World, build_world)

N_DEVICES = 8    # 0-2 customer devices, 3 guest checkout, 5-7 attacker devices
N_IPS = 12       # 0-2 home, 3-5 mobile, 7 external/guest, 8-11 attacker
GUEST_DEVICE, GUEST_IP = 3, 7
FIRST_EVENT_DT_HOURS = 168.0

# ---- concept catalog --------------------------------------------------------
CONCEPT_LEVELS = {
    # L0 — row
    "card_not_present": 0, "magstripe_fallback": 0, "atm_withdrawal": 0,
    "micro_amount": 0, "round_amount": 0, "amount_gt_500": 0, "fenceable_mcc": 0,
    "gift_card_mcc": 0, "crypto_mcc": 0, "foreign_country": 0, "night_local": 0,
    "is_declined": 0, "do_not_honor": 0, "cvv_failure": 0, "avs_mismatch": 0,
    "three_ds_failed": 0, "pin_verified": 0,
    # L1 — trailing-window / history
    "short_burst": 1, "rapid_fire": 1, "new_country": 1, "new_device": 1,
    "new_ip": 1, "velocity_spike": 1, "impossible_travel": 1, "new_merchant": 1,
    "spend_ramp": 1,
    # L2 — entity / latent
    "unusual_country": 2, "on_holiday": 2, "account_young": 2, "amount_z_extreme": 2,
}
CONCEPT_NAMES = list(CONCEPT_LEVELS)

# Target |corr(concept, label_true)| bands at the ~0.6% event-level fraud rate.
# Point-biserial correlations are small at realistic prevalence; the validation
# report shows corr, precision, and lift together, and additionally enforces a
# global precision ceiling (no concept may be a near-deterministic detector).
CORR_BANDS = {
    "card_not_present": (0.00, 0.06), "magstripe_fallback": (0.03, 0.20),
    "atm_withdrawal": (0.00, 0.06), "micro_amount": (0.01, 0.10),
    "round_amount": (0.00, 0.05), "amount_gt_500": (0.02, 0.12),
    "fenceable_mcc": (0.00, 0.10), "gift_card_mcc": (0.01, 0.10),
    "crypto_mcc": (0.00, 0.09), "foreign_country": (0.01, 0.10),
    "night_local": (0.00, 0.10), "is_declined": (0.01, 0.12),
    "do_not_honor": (0.00, 0.10), "cvv_failure": (0.04, 0.20),
    "avs_mismatch": (0.02, 0.14), "three_ds_failed": (0.02, 0.14),
    "pin_verified": (0.00, 0.05), "short_burst": (0.01, 0.10),
    "rapid_fire": (0.05, 0.25), "new_country": (0.01, 0.12),
    "new_device": (0.02, 0.18), "new_ip": (0.02, 0.18),
    "velocity_spike": (0.02, 0.15), "impossible_travel": (0.03, 0.18),
    "new_merchant": (0.01, 0.10), "spend_ramp": (0.01, 0.12),
    "unusual_country": (0.02, 0.14), "on_holiday": (0.00, 0.05),
    "account_young": (0.00, 0.06), "amount_z_extreme": (0.02, 0.14),
}
# Precision ceiling: max allowed P(fraud | concept). Anything above this is a
# de-facto label leak regardless of what the correlation band says.
PRECISION_CEILING = 0.60

# Declarative concept -> input-cell dependencies (the definition of record's
# read set). Scopes: "decision", "window:<k>" (trailing k events), "history"
# (all prior events), "trailing:<d>d" (trailing d days). `gradeable: False`
# concepts have no (or an incomplete) input-cell footprint — entity metadata —
# and must be excluded from input-attribution grading.
CONCEPT_INPUT_DEPS = {
    "card_not_present": [("channel", "decision")],
    "magstripe_fallback": [("entry", "decision")],
    "atm_withdrawal": [("channel", "decision")],
    "micro_amount": [("amount", "decision")],
    "round_amount": [("amount", "decision")],
    "amount_gt_500": [("amount", "decision")],
    "fenceable_mcc": [("mcc", "decision")],
    "gift_card_mcc": [("mcc", "decision")],
    "crypto_mcc": [("mcc", "decision")],
    "foreign_country": [("country", "decision")],
    "night_local": [("hour", "decision")],
    "is_declined": [("decline", "decision")],
    "do_not_honor": [("decline", "decision")],
    "cvv_failure": [("cvv", "decision")],
    "avs_mismatch": [("avs", "decision")],
    "three_ds_failed": [("tds", "decision")],
    "pin_verified": [("pin", "decision")],
    "short_burst": [("ts", "window:8")],
    "rapid_fire": [("ts", "window:8")],
    "new_country": [("country", "decision"), ("country", "history")],
    "new_device": [("device", "decision"), ("device", "history")],
    "new_ip": [("ip", "decision"), ("ip", "history")],
    "velocity_spike": [("ts", "trailing:1d"), ("ts", "history")],
    "impossible_travel": [("country", "decision"), ("ts", "decision"),
                          ("channel", "decision"), ("country", "history"), ("ts", "history")],
    "new_merchant": [("merchant", "decision"), ("merchant", "history")],
    "spend_ramp": [("amount", "trailing:10d"), ("amount", "history"), ("ts", "history")],
    "unusual_country": [("country", "decision"), ("country", "history")],
    "on_holiday": [("country", "window:6")],   # latent; observable footprint proxy
    "account_young": [("ts", "decision")],     # + customer metadata (signup_day)
    "amount_z_extreme": [("amount", "decision"), ("amount", "history")],
}
CONCEPT_GRADEABLE = {n: True for n in CONCEPT_NAMES}
CONCEPT_GRADEABLE["account_young"] = False   # needs signup_day entity metadata
CONCEPT_GRADEABLE["on_holiday"] = False      # latent; deps are a proxy footprint
CONCEPT_GRADEABLE["unusual_country"] = False # needs known_countries entity metadata

# Template defining sets: the concepts a typology's mechanism *can* express
# through. Per-event ground truth additionally exports the realized values and
# the intersection (`defines_realized`) — grade against the intersection.
TYPOLOGY_DEFINING = {
    "card_testing": ["rapid_fire", "micro_amount", "card_not_present", "cvv_failure"],
    "enumeration_attack": ["rapid_fire", "card_not_present", "cvv_failure",
                           "gift_card_mcc", "crypto_mcc"],
    "stolen_card_cnp": ["card_not_present", "amount_z_extreme", "fenceable_mcc",
                        "gift_card_mcc", "avs_mismatch", "unusual_country"],
    "account_takeover": ["new_device", "new_ip", "unusual_country",
                         "amount_z_extreme", "three_ds_failed"],
    "counterfeit_pos": ["magstripe_fallback", "impossible_travel", "foreign_country"],
    "lost_stolen_pos": ["atm_withdrawal", "night_local", "velocity_spike"],
    "cpp_cashout": ["magstripe_fallback", "foreign_country", "amount_z_extreme"],
    "bust_out": ["spend_ramp", "velocity_spike", "amount_z_extreme", "fenceable_mcc"],
    "slow_stolen_card": ["card_not_present", "fenceable_mcc", "new_merchant",
                         "unusual_country"],
    "first_party": [],
}

# Why is each typology detectable — the diagnostic-matrix axis.
PROVENANCE = {
    "card_testing": "velocity", "enumeration_attack": "velocity",
    "stolen_card_cnp": "point_anomaly", "account_takeover": "long_baseline",
    "counterfeit_pos": "geo_velocity", "lost_stolen_pos": "geo_velocity",
    "cpp_cashout": "relational_cpp", "bust_out": "ramp_trajectory",
    "slow_stolen_card": "novel_pattern", "first_party": "none",
}
TIER = {
    "card_testing": "2", "enumeration_attack": "2", "stolen_card_cnp": "2",
    "counterfeit_pos": "2", "lost_stolen_pos": "2", "slow_stolen_card": "2",
    "account_takeover": "3", "cpp_cashout": "3", "bust_out": "3",
    "first_party": "X",
}
# concepts whose presence makes a legit event "anomalous-looking" (tier 1 bait)
_TIER1_CONCEPTS = ["foreign_country", "short_burst", "rapid_fire",
                   "velocity_spike", "night_local", "amount_z_extreme", "new_country",
                   "new_device", "new_ip", "unusual_country",
                   "impossible_travel", "spend_ramp", "magstripe_fallback",
                   "cvv_failure", "avs_mismatch", "three_ds_failed"]


@dataclass
class GenConfig:
    n_customers: int = 1200
    n_merchants: int = 400
    days: float = 360.0
    cutoff_day: float = 270.0          # temporal train/test split
    seed: int = 0
    fraud_event_rate: float = 0.006    # share of events that are fraud (label_true)
    typ_mix: dict = field(default_factory=lambda: {
        "card_testing": 0.15, "enumeration_attack": 0.10, "stolen_card_cnp": 0.14,
        "account_takeover": 0.13, "counterfeit_pos": 0.09, "lost_stolen_pos": 0.08,
        "cpp_cashout": 0.10, "bust_out": 0.08, "first_party": 0.08,
        "slow_stolen_card": 0.05})
    # per-typology ablation switches
    typ_enabled: dict = field(default_factory=dict)
    novel_typologies: tuple = ("slow_stolen_card",)   # planted only after cutoff
    # innocent-twin rates (set any to 0.0 to reproduce the v2 leakage failure)
    legit_cvv_fail: float = 0.015
    legit_avs_fail: float = 0.025
    legit_tds_fail: float = 0.015
    legit_magstripe: float = 0.010
    legit_guest_checkout: float = 0.10
    legit_border_hop: float = 0.02
    # legit process shape
    session_child_rate: float = 0.30
    habit_p: float = 0.55
    atm_rate_scale: float = 1.0
    # labels
    report_delay_shape: float = 2.0
    report_delay_scale: float = 12.0   # mean delay 24d, median ~20d
    unreported_fraud: float = 0.12
    false_chargeback: float = 0.0008

    def enabled(self, typ: str) -> bool:
        return self.typ_enabled.get(typ, True)


@dataclass
class Campaign:
    id: str
    typology: str
    cid: int
    t0: float
    params: dict


STREAM_COLS = ["ts", "amount", "channel", "entry", "mcc", "country", "merchant",
               "device", "ip", "cvv", "avs", "tds", "pin", "decline"]
LATENT_COLS = ["on_trip", "session", "sub", "injected"]


# ---------------------------------------------------------------------------
# legit stream (pure, keyed, toggle-aware with positional noise)
# ---------------------------------------------------------------------------


def _merchant_pools(world: World):
    """Precomputed per-country sampling pools (mature POS, fresh, online)."""
    m = world.merchants
    pools = {}
    mature = (m.birth_day < 0)
    for c in range(N_COUNTRIES):
        pos = np.where((m.country == c) & ~m.is_atm & mature)[0]
        w = m.popularity[pos]
        pools[("pos", c)] = (pos, np.cumsum(w) / w.sum())
        atm = np.where((m.country == c) & m.is_atm)[0]
        pools[("atm", c)] = atm
        onl = np.where(m.online & (m.country == c) & mature)[0]
        if len(onl) == 0:                       # tiny catalogs: fall back to any online
            onl = np.where(m.online & mature)[0]
        w = m.popularity[onl]
        pools[("cnp_dom", c)] = (onl, np.cumsum(w) / w.sum())
    onl = np.where(m.online & mature)[0]
    w = m.popularity[onl]
    pools[("cnp_any",)] = (onl, np.cumsum(w) / w.sum())
    pools[("fresh",)] = np.where(m.birth_day >= 0)[0]
    return pools


def _pick(pool_cdf, u):
    ids, cdf = pool_cdf
    return int(ids[np.searchsorted(cdf, u * cdf[-1])])


def _legit_stream(cfg: GenConfig, world: World, cid: int, pools,
                  travel: bool = True, device_upgrade: bool = True) -> dict:
    """Generate one customer's legit stream. All draws come from per-process
    generators consumed positionally, so the `travel` / `device_upgrade`
    toggles change *only* their own latent's consequences (noise-matched)."""
    cust = world.customers[cid]
    arch = ARCHETYPES[cust.archetype]
    seed, D = cfg.seed, cfg.days
    start = max(0.0, cust.signup_day)

    # -- arrivals (counts and times are toggle-invariant) ---------------------
    r_arr = key_rng(seed, "stream", cid, "arrivals")
    days_idx = np.arange(int(np.ceil(D)))
    dom = days_idx % 30 + 1
    mult = np.where((dom >= cust.payday) & (dom <= cust.payday + 2), 1.6, 1.0)
    mult = mult * np.where(days_idx % 7 >= 5, 1.25, 1.0)
    lam = arch["rate"] * mult
    lam[days_idx < start] = 0.0
    n_day = r_arr.poisson(lam)
    n_base = int(n_day.sum())
    day_of = np.repeat(days_idx, n_day).astype(float)
    is_night = r_arr.random(n_base) < arch["night"]
    lo, hi = arch["active"]
    hrs = np.where(is_night, r_arr.uniform(0.0, 5.0, n_base),
                   r_arr.uniform(lo, hi, n_base) % 24.0)
    ts = day_of + hrs / 24.0 + r_arr.uniform(0, 1 / 1440, n_base)
    # Hawkes-lite session children (heavy-tailed inter-arrivals)
    n_child = r_arr.poisson(cfg.session_child_rate, n_base)
    gaps = r_arr.exponential(0.12, int(n_child.sum()))  # hours
    child_ts = np.repeat(ts, n_child) + np.concatenate(
        [np.cumsum(gaps[s - k:s]) for s, k in zip(np.cumsum(n_child), n_child) if k]
    ) / 24.0 if n_child.sum() else np.empty(0)
    sess = np.concatenate([np.zeros(n_base, bool), np.ones(len(child_ts), bool)])
    ts = np.concatenate([ts, child_ts])
    # subscriptions (deterministic schedule, keyed jitter)
    sub_ts, sub_m, sub_amt = [], [], []
    for j, (m_id, period, phase, amt) in enumerate(cust.subscriptions):
        r_s = key_rng(seed, "stream", cid, "sub", j)
        t = phase
        while t < D:
            if t >= start:
                sub_ts.append(t + r_s.uniform(-0.1, 0.1))
                sub_m.append(m_id)
                sub_amt.append(amt)
            else:
                r_s.uniform(-0.1, 0.1)
            t += period
    sub_flag = np.concatenate([np.zeros(len(ts), bool), np.ones(len(sub_ts), bool)])
    sess = np.concatenate([sess, np.zeros(len(sub_ts), bool)])
    ts = np.concatenate([ts, np.array(sub_ts, float)])
    order = np.argsort(ts, kind="stable")
    ts, sess, sub_flag = ts[order], sess[order], sub_flag[order]
    keep = ts < D
    ts, sess, sub_flag = ts[keep], sess[keep], sub_flag[keep]
    n = len(ts)
    sub_merchant = np.full(n, -1)
    sub_amount = np.full(n, np.nan)
    if sub_ts:
        # positions of subscription events after sorting/clipping
        pos = np.where(sub_flag)[0]
        srt = np.argsort(np.array(sub_ts))
        kept = np.array(sub_ts, float)[srt] < D
        sub_merchant[pos] = np.array(sub_m)[srt][kept][: len(pos)]
        sub_amount[pos] = np.array(sub_amt)[srt][kept][: len(pos)]

    # -- travel episodes (latent; always drawn, applied iff toggle) -----------
    r_tr = key_rng(seed, "stream", cid, "travel")
    n_trips = int(r_tr.poisson(arch["travel_trips_yr"] * D / 365.0))
    episodes = []
    for _ in range(n_trips):
        t0 = r_tr.uniform(start, D)
        length = r_tr.uniform(2, 9)
        known_away = [c for c in cust.known_countries if c != cust.home]
        if known_away and r_tr.random() < 0.5:
            dest = int(known_away[int(r_tr.random() * len(known_away))])
        else:
            dest = int((cust.home + r_tr.integers(1, N_COUNTRIES)) % N_COUNTRIES)
        episodes.append((t0, t0 + length, dest))
    u_border = r_tr.random(n)
    on_trip = np.zeros(n, bool)
    trip_dest = np.full(n, -1)
    if travel:
        for t0, t1, dest in episodes:
            m = (ts >= t0) & (ts < t1)
            on_trip |= m
            trip_dest[m] = dest

    # -- devices (latent upgrade; always drawn) --------------------------------
    r_dev = key_rng(seed, "stream", cid, "device")
    has_upgrade = r_dev.random() < 0.4 * D / 365.0
    upgrade_day = r_dev.uniform(min(start + 10, D), D)  # always drawn (noise alignment)
    upgrade_dev = 4 + int(r_dev.random() * 4)   # same id space attackers use
    u_dev = r_dev.random(n)
    u_ip = r_dev.random(n)
    u_guest = r_dev.random(n)

    # -- merchant / channel selection ------------------------------------------
    r_mer = key_rng(seed, "stream", cid, "merchant")
    u_atm = r_mer.random(n)
    u_chan = r_mer.random(n)
    u_habit = r_mer.random(n)
    u_dom = r_mer.random(n)
    u_fresh = r_mer.random(n)
    u_pick = r_mer.random(n)

    # -- amounts ---------------------------------------------------------------
    r_amt = key_rng(seed, "stream", cid, "amount")
    z_amt = r_amt.standard_normal(n)
    u_m1 = r_amt.random(n)

    # -- verification / declines -----------------------------------------------
    r_ver = key_rng(seed, "stream", cid, "verify")
    u_entry = r_ver.random(n)
    u_cvv = r_ver.random(n)
    u_avs = r_ver.random(n)
    u_tds = r_ver.random(n)
    u_dec = r_ver.random(n)
    u_dec2 = r_ver.random(n)

    mw = world.merchants
    fresh_ids = pools[("fresh",)]
    chan = np.zeros(n, int)
    merch = np.zeros(n, int)
    mccs = np.zeros(n, int)
    country = np.full(n, cust.home)
    amount = np.zeros(n)
    entry = np.zeros(n, int)
    device = np.zeros(n, int)
    ip = np.zeros(n, int)
    cvv = np.zeros(n, int)
    avs = np.zeros(n, int)
    tds = np.zeros(n, int)
    pin = np.zeros(n, int)
    decline = np.zeros(n, int)
    arch_mcc_cdf = np.cumsum(arch["mcc_p"])
    spend_log = np.log(arch["spend"])

    for i in range(n):
        here = trip_dest[i] if on_trip[i] else cust.home
        if sub_flag[i]:
            m_id = int(sub_merchant[i])
            ch = CHANNELS["CNP"]
        elif u_atm[i] < 0.04 * cfg.atm_rate_scale * (arch["atm"] / 0.05):
            pool = pools[("atm", here)]
            m_id = int(pool[int(u_pick[i] * len(pool))])
            ch = CHANNELS["ATM"]
        elif u_chan[i] < arch["chan_cnp"]:
            ch = CHANNELS["CNP"]
            if u_fresh[i] < 0.04 and len(fresh_ids):
                born = fresh_ids[(mw.birth_day[fresh_ids] < ts[i]) & mw.online[fresh_ids]]
                m_id = int(born[int(u_pick[i] * len(born))]) if len(born) else \
                    _pick(pools[("cnp_any",)], u_pick[i])
            elif u_dom[i] < 0.75:
                m_id = _pick(pools[("cnp_dom", cust.home)], u_pick[i])
            else:
                m_id = _pick(pools[("cnp_any",)], u_pick[i])
        else:
            ch = CHANNELS["POS"]
            if u_border[i] < cfg.legit_border_hop and not on_trip[i]:
                here = (cust.home + 1) % N_COUNTRIES
            if not on_trip[i] and here == cust.home and u_habit[i] < cfg.habit_p:
                m_id = int(cust.habit_merchants[int(u_pick[i] * len(cust.habit_merchants))])
            elif u_fresh[i] < 0.04 and len(fresh_ids):
                born = fresh_ids[(mw.birth_day[fresh_ids] < ts[i])
                                 & (mw.country[fresh_ids] == here) & ~mw.is_atm[fresh_ids]]
                m_id = int(born[int(u_pick[i] * len(born))]) if len(born) else \
                    _pick(pools[("pos", here)], u_pick[i])
            else:
                m_id = _pick(pools[("pos", here)], u_pick[i])

        merch[i] = m_id
        chan[i] = ch
        mc = int(mw.mcc[m_id])
        # during trips POS spending skews to restaurants/travel and runs hotter
        if on_trip[i] and ch == CHANNELS["POS"] and u_dom[i] < 0.3:
            mc = MCC["restaurant"] if u_dom[i] < 0.2 else MCC["travel"]
        mccs[i] = mc
        country[i] = mw.country[m_id] if ch != CHANNELS["POS"] else here
        if ch == CHANNELS["ATM"]:
            country[i] = here
        # amount
        if sub_flag[i]:
            amount[i] = sub_amount[i]
        elif ch == CHANNELS["ATM"]:
            amount[i] = 20.0 * (2 + int(u_m1[i] * 14))
        else:
            mu, sg = MCC_AMOUNT[mc]
            a = float(np.exp(mu + spend_log + mw.ticket_shift[m_id]
                             + (0.25 if on_trip[i] else 0.0) + sg * z_amt[i]))
            if u_m1[i] > 0.965:                 # parking / vending / app trials
                a = 0.5 + 1.4 * (u_m1[i] - 0.965) / 0.035
            elif u_m1[i] < 0.18:
                a = np.floor(a) + 0.99
            elif u_m1[i] < 0.28:
                a = max(10.0, np.round(a / 10.0) * 10.0)
            amount[i] = round(a, 2)
        # entry / device / verification
        if ch == CHANNELS["CNP"]:
            entry[i] = ENTRY["cnp"]
            if u_guest[i] < cfg.legit_guest_checkout:
                device[i], ip[i] = GUEST_DEVICE, GUEST_IP
            else:
                # rotate across owned devices: short windows see "new" devices
                # on legit traffic all the time; long histories do not
                if cust.n_devices > 2 and u_dev[i] < 0.15:
                    d = 2
                elif cust.n_devices > 1 and u_dev[i] < 0.45:
                    d = 1
                else:
                    d = 0
                upgraded = device_upgrade and has_upgrade and ts[i] >= upgrade_day
                device[i] = upgrade_dev if (upgraded and d == 0) else d
                if on_trip[i] and u_ip[i] < 0.5:            # hotel wifi / roaming
                    ip[i] = 8 + int(u_ip[i] * 8) % 4
                elif u_ip[i] < 0.06:                        # mobile networks
                    ip[i] = 3 + int(u_ip[i] / 0.06 * 3)
                else:
                    ip[i] = min(device[i], 2)
            cvv[i] = CVV["fail"] if u_cvv[i] < cfg.legit_cvv_fail else CVV["pass"]
            avs[i] = AVS["fail"] if u_avs[i] < cfg.legit_avs_fail else AVS["pass"]
            tds[i] = (TDS["fail"] if u_tds[i] < cfg.legit_tds_fail
                      else TDS["pass"] if u_tds[i] < 0.30 else TDS["frictionless"])
        else:
            cvv[i], avs[i], tds[i] = CVV["na"], AVS["na"], TDS["na"]
            if ch == CHANNELS["ATM"]:
                entry[i], pin[i] = ENTRY["chip"], 1
            else:
                if u_entry[i] < cfg.legit_magstripe:
                    entry[i] = ENTRY["magstripe"]
                elif u_entry[i] < 0.55:
                    entry[i], pin[i] = ENTRY["chip"], 1
                else:
                    entry[i] = ENTRY["contactless"]
        # declines
        if cvv[i] == CVV["fail"] or tds[i] == TDS["fail"]:
            if u_dec2[i] < 0.7:
                decline[i] = DECLINE["verification"]
        elif u_dec[i] < 0.015:
            decline[i] = DECLINE["nsf"]
        elif u_dec[i] < 0.019:
            decline[i] = DECLINE["dnh"]

    return dict(ts=ts, amount=amount, channel=chan, entry=entry, mcc=mccs,
                country=country, merchant=merch, device=device, ip=ip, cvv=cvv,
                avs=avs, tds=tds, pin=pin, decline=decline,
                on_trip=on_trip.astype(int), session=sess.astype(int),
                sub=sub_flag.astype(int), injected=np.zeros(n, int),
                episodes=episodes)


# ---------------------------------------------------------------------------
# campaigns: planning + removable injection overlays
# ---------------------------------------------------------------------------

_EVENTS_PER_CAMPAIGN = {
    "card_testing": 6.5, "enumeration_attack": 7.5, "stolen_card_cnp": 2.0,
    "account_takeover": 4.5, "counterfeit_pos": 1.5, "lost_stolen_pos": 3.3,
    "cpp_cashout": 1.5,   # per victim-campaign
    "bust_out": 16.0, "first_party": 6.5, "slow_stolen_card": 3.0,
}


def _cashout_merchant(rng, world: World, t0: float, online_only=True):
    """Sample a cash-out merchant with tail + fresh-merchant bias — the planted
    merchant-metadata signal (fraud concentrates where ID history is thin)."""
    m = world.merchants
    ok = ~m.is_atm & (m.birth_day < t0)
    if online_only:
        ok &= m.online
    ids = np.where(ok)[0]
    w = m.popularity[ids] ** -0.3
    fresh = (m.birth_day[ids] >= 0) & (m.birth_day[ids] > t0 - 90)
    w = w * np.where(fresh, 6.0, 1.0)
    cdf = np.cumsum(w)
    return int(ids[np.searchsorted(cdf, rng.random() * cdf[-1])])


def plan_campaigns(cfg: GenConfig, world: World, streams: dict) -> list:
    rng = key_rng(cfg.seed, "plan")
    total = sum(len(s["ts"]) for s in streams.values())
    target = cfg.fraud_event_rate * total
    mix = {t: w for t, w in cfg.typ_mix.items() if cfg.enabled(t)}
    ssum = sum(mix.values())
    campaigns, used = [], set()
    n_cust = len(world.customers)
    elig = [c for c in range(n_cust) if len(streams[c]["ts"]) >= 25]

    # merchant -> [(cid, ts)] visit index for CPP victim cohorts
    visits = {}
    for c in elig:
        s = streams[c]
        pos = np.where((s["channel"] == CHANNELS["POS"]) & (s["injected"] == 0))[0]
        for i in pos[:: max(1, len(pos) // 40)]:
            visits.setdefault(int(s["merchant"][i]), []).append((c, float(s["ts"][i])))

    def fresh_victim():
        for _ in range(200):
            c = int(elig[int(rng.random() * len(elig))])
            if c not in used:
                used.add(c)
                return c
        return None

    idx = 0
    for typ, w in mix.items():
        n_events_target = target * w / ssum
        n_camp = max(1, int(round(n_events_target / _EVENTS_PER_CAMPAIGN[typ])))
        if typ == "cpp_cashout":
            # one breach -> several victim-campaigns sharing a campaign id
            per_breach = 6
            n_breach = max(1, int(round(n_camp / per_breach)))
            for b in range(n_breach):
                tb = rng.uniform(40, cfg.days - 70)
                cands = sorted(visits, key=lambda m: -len(visits[m]))[:60]
                m_id = None
                for m in rng.permutation(cands):
                    vs = [(c, t) for c, t in visits[int(m)] if tb <= t <= tb + 14 and c not in used]
                    if len(vs) >= 3:
                        m_id, vs_ok = int(m), vs
                        break
                if m_id is None:
                    continue
                take = min(per_breach, len(vs_ok))
                sel = rng.choice(len(vs_ok), size=take, replace=False)
                for k in sel:
                    c, tvisit = vs_ok[int(k)]
                    used.add(c)
                    campaigns.append(Campaign(
                        id=f"cpp{b}", typology=typ, cid=c,
                        t0=float(tvisit + rng.uniform(15, 40)),
                        params={"merchant": m_id, "breach_start": float(tb)}))
            continue
        for _ in range(n_camp):
            c = fresh_victim()
            if c is None:
                break
            s = streams[c]
            start_lo = max(30.0, float(s["ts"][0]) + 5)
            if typ in cfg.novel_typologies:
                t0 = rng.uniform(cfg.cutoff_day + 2, cfg.days - 10)
            elif typ == "bust_out":
                t0 = rng.uniform(max(90.0, start_lo + 45), cfg.days - 20)
            else:
                t0 = rng.uniform(start_lo, cfg.days - 5)
            params = {}
            if typ == "counterfeit_pos":
                # anchor shortly after a real home-country POS event
                pos = np.where((s["channel"] == CHANNELS["POS"])
                               & (s["country"] == world.customers[c].home)
                               & (s["ts"] > start_lo) & (s["ts"] < cfg.days - 1))[0]
                if not len(pos):
                    continue
                anchor = float(s["ts"][int(pos[int(rng.random() * len(pos))])])
                t0 = anchor + rng.uniform(0.02, 0.09)  # 0.5–2.2h later
                params["anchor_ts"] = anchor
            campaigns.append(Campaign(id=f"{typ[:4]}{idx}", typology=typ, cid=c,
                                      t0=float(t0), params=params))
            idx += 1
    return campaigns


def _inject(cfg: GenConfig, world: World, camp: Campaign, stream: dict) -> dict:
    """Build the campaign's injected events / relabel mask / suppression mask.
    Pure function of (campaign, clean stream) with campaign-keyed RNG."""
    rng = key_rng(cfg.seed, "camp", camp.id, camp.cid)
    cust = world.customers[camp.cid]
    home = cust.home
    typ = camp.typology
    mu_c = float(np.median(np.log(np.maximum(stream["amount"], 0.5)))) \
        if len(stream["amount"]) else 3.5

    def rows(k):
        return dict(ts=np.zeros(k), amount=np.zeros(k),
                    channel=np.full(k, CHANNELS["CNP"]), entry=np.full(k, ENTRY["cnp"]),
                    mcc=np.zeros(k, int), country=np.full(k, home),
                    merchant=np.zeros(k, int), device=np.full(k, GUEST_DEVICE),
                    ip=np.full(k, GUEST_IP), cvv=np.full(k, CVV["pass"]),
                    avs=np.full(k, AVS["pass"]), tds=np.full(k, TDS["frictionless"]),
                    pin=np.zeros(k, int), decline=np.zeros(k, int))

    ev, relabel_mask, suppress_after = None, None, None

    if typ == "card_testing":
        k = int(rng.integers(4, 9))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, 10 / 1440, k))  # ~10 minutes
        ev["amount"] = np.round(rng.uniform(0.5, 1.9, k), 2)
        test_m = [_cashout_merchant(rng, world, camp.t0) for _ in range(3)]
        ev["merchant"] = rng.choice(test_m, size=k)
        ev["mcc"] = world.merchants.mcc[ev["merchant"]]
        fail = rng.random(k) < 0.65
        ev["cvv"] = np.where(fail, CVV["fail"], CVV["pass"])
        ev["decline"] = np.where(fail & (rng.random(k) < 0.7), DECLINE["verification"],
                                 np.where(rng.random(k) < 0.15, DECLINE["dnh"], DECLINE["none"]))
        if rng.random() < 0.6:  # cash-out hours later
            co = rows(1)
            co["ts"][:] = camp.t0 + rng.uniform(2, 10) / 24.0
            co["amount"][:] = round(float(np.exp(rng.normal(6.0, 0.5))), 2)
            m = _cashout_merchant(rng, world, camp.t0)
            co["merchant"][:], co["mcc"][:] = m, world.merchants.mcc[m]
            co["country"][:] = world.merchants.country[m]
            ev = {c: np.concatenate([ev[c], co[c]]) for c in ev}

    elif typ == "enumeration_attack":
        k = int(rng.integers(5, 11))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, 6 / 1440, k))
        ev["amount"] = np.full(k, float(rng.choice([1.0, 1.5, 0.99])))
        m = world.merchants
        pool = np.where(m.online & np.isin(m.mcc, [MCC["giftcard"], MCC["crypto"]]))[0]
        mm = int(pool[int(rng.random() * len(pool))])
        ev["merchant"][:], ev["mcc"][:] = mm, m.mcc[mm]
        ev["country"][:] = m.country[mm]
        ev["cvv"] = np.where(rng.random(k) < 0.8, CVV["fail"], CVV["pass"])
        ev["decline"] = np.where(ev["cvv"] == CVV["fail"],
                                 np.where(rng.random(k) < 0.75, DECLINE["verification"], 0), 0)

    elif typ == "stolen_card_cnp":
        k = int(rng.integers(1, 4))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, 1.0, k))
        ev["amount"] = np.round(np.exp(rng.normal(6.3, 0.5, k)), 2)
        for i in range(k):
            m = _cashout_merchant(rng, world, camp.t0)
            ev["merchant"][i], ev["mcc"][i] = m, world.merchants.mcc[m]
            ev["country"][i] = world.merchants.country[m]
        ev["avs"] = np.where(rng.random(k) < 0.45, AVS["fail"], AVS["pass"])
        ev["tds"] = np.where(rng.random(k) < 0.2, TDS["fail"], TDS["frictionless"])

    elif typ == "account_takeover":
        k = 1 + int(rng.integers(2, 5))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(np.concatenate([[0.0], rng.uniform(0.05, 2.0, k - 1)]))
        dev = int(5 + rng.integers(0, 3))
        ev["device"][:] = dev
        ev["ip"][:] = int(8 + rng.integers(0, 4))
        ev["amount"][0] = round(float(rng.uniform(1, 9)), 2)          # probe
        ev["amount"][1:] = np.round(np.exp(rng.normal(5.8, 0.5, k - 1)), 2)
        for i in range(k):
            m = _cashout_merchant(rng, world, camp.t0)
            ev["merchant"][i], ev["mcc"][i] = m, world.merchants.mcc[m]
            ev["country"][i] = world.merchants.country[m] if rng.random() < 0.5 else home
        # keep short-window tells weak: the planted signal is the contradiction
        # with the customer's LONG device/geo baseline, not verification noise
        ev["tds"] = np.where(rng.random(k) < 0.20, TDS["fail"], TDS["pass"])
        ev["avs"] = np.where(rng.random(k) < 0.20, AVS["fail"], AVS["pass"])

    elif typ == "counterfeit_pos":
        k = int(rng.integers(1, 3))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, 0.15, k))
        ev["channel"][:] = CHANNELS["POS"]
        ev["entry"][:] = ENTRY["magstripe"]
        dest = int((home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES)
        ev["country"][:] = dest
        ev["device"][:], ev["ip"][:] = 0, 0
        ev["cvv"][:], ev["avs"][:], ev["tds"][:] = CVV["na"], AVS["na"], TDS["na"]
        ev["amount"] = np.round(np.exp(rng.normal(5.6, 0.6, k)), 2)
        pool = np.where((world.merchants.country == dest) & ~world.merchants.is_atm)[0]
        sel = pool[rng.integers(0, len(pool), k)]
        ev["merchant"], ev["mcc"] = sel, world.merchants.mcc[sel]

    elif typ == "lost_stolen_pos":
        day = np.floor(camp.t0)
        t0 = day + rng.uniform(1, 4) / 24.0   # small hours
        k = int(rng.integers(2, 5))
        ev = rows(k)
        ev["ts"] = t0 + np.sort(rng.uniform(0, 1.5 / 24.0, k))
        ev["channel"][:] = CHANNELS["ATM"]
        ev["entry"][:], ev["pin"][:] = ENTRY["chip"], 1
        ev["device"][:], ev["ip"][:] = 0, 0
        ev["cvv"][:], ev["avs"][:], ev["tds"][:] = CVV["na"], AVS["na"], TDS["na"]
        ev["amount"] = 20.0 * (5 + rng.integers(0, 13, k))
        m = world.merchants
        pool = np.where(m.is_atm & (m.country == home))[0]
        sel = pool[rng.integers(0, len(pool), k)]
        ev["merchant"], ev["mcc"] = sel, m.mcc[sel]

    elif typ == "cpp_cashout":
        k = int(rng.integers(1, 3))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, 0.2, k))
        ev["channel"][:] = CHANNELS["POS"]
        ev["entry"][:] = ENTRY["magstripe"]
        dest = int((home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES)
        ev["country"][:] = dest
        ev["device"][:], ev["ip"][:] = 0, 0
        ev["cvv"][:], ev["avs"][:], ev["tds"][:] = CVV["na"], AVS["na"], TDS["na"]
        ev["amount"] = np.round(np.exp(rng.normal(5.9, 0.5, k)), 2)
        pool = np.where((world.merchants.country == dest) & ~world.merchants.is_atm)[0]
        sel = pool[rng.integers(0, len(pool), k)]
        ev["merchant"], ev["mcc"] = sel, world.merchants.mcc[sel]

    elif typ == "bust_out":
        ramp_len = float(rng.uniform(10, 16))
        k = int(rng.integers(12, 22))
        frac = np.sort(rng.random(k) ** 0.5)          # density increases
        ev = rows(k)
        ev["ts"] = camp.t0 + frac * ramp_len
        ev["amount"] = np.round(np.exp(mu_c + 0.8 + 1.8 * frac
                                       + rng.normal(0, 0.3, k)), 2)
        cnp = rng.random(k) < 0.7
        ev["channel"] = np.where(cnp, CHANNELS["CNP"], CHANNELS["POS"])
        ev["entry"] = np.where(cnp, ENTRY["cnp"], ENTRY["chip"])
        ev["pin"] = np.where(~cnp, 1, 0)
        ev["device"][:] = 0                            # their own device/card
        ev["ip"][:] = 0
        ev["cvv"] = np.where(cnp, CVV["pass"], CVV["na"])
        ev["avs"] = np.where(cnp, AVS["pass"], AVS["na"])
        ev["tds"] = np.where(cnp, TDS["frictionless"], TDS["na"])
        m = world.merchants
        pool = np.where(np.isin(m.mcc, [MCC["electronics"], MCC["giftcard"],
                                        MCC["gambling"], MCC["crypto"]]) & ~m.is_atm)[0]
        sel = pool[rng.integers(0, len(pool), k)]
        ev["merchant"], ev["mcc"] = sel, m.mcc[sel]
        ev["country"] = np.where(cnp, m.country[sel], home)
        suppress_after = camp.t0 + ramp_len            # then the account vanishes

    elif typ == "slow_stolen_card":
        # NOVEL (test-window only): inverted signature — slow pace, plausible
        # amounts, verification passes; punishes velocity-pattern memorization.
        k = int(rng.integers(2, 5))
        ev = rows(k)
        ev["ts"] = camp.t0 + np.sort(rng.uniform(0, rng.uniform(3, 8), k))
        ev["amount"] = np.round(np.exp(mu_c + 0.7 + rng.normal(0, 0.3, k)), 2)
        for i in range(k):
            m = _cashout_merchant(rng, world, camp.t0)
            ev["merchant"][i], ev["mcc"][i] = m, world.merchants.mcc[m]
            ev["country"][i] = world.merchants.country[m] if rng.random() < 0.5 else home

    elif typ == "first_party":
        # the customer disputes their OWN genuine purchases: label overlay only
        k = int(rng.integers(4, 10))
        win = (stream["ts"] >= camp.t0) & (stream["ts"] <= camp.t0 + 21) \
            & (stream["injected"] == 0)
        cand = np.where(win)[0]
        relabel_mask = rng.choice(cand, size=min(k, len(cand)), replace=False) \
            if len(cand) else None

    if ev is not None:
        keep = ev["ts"] < cfg.days
        ev = {c: v[keep] for c, v in ev.items()}
    return dict(events=ev, relabel=relabel_mask, suppress_after=suppress_after)


def apply_campaigns(cfg: GenConfig, world: World, cid: int, stream: dict,
                    camps: list, enabled: bool = True) -> dict:
    """Merge campaign overlays into a customer's stream. With enabled=False the
    clean stream is returned in the same format (the counterfactual)."""
    n0 = len(stream["ts"])
    label = np.zeros(n0, int)
    typ = np.array([""] * n0, dtype=object)
    cids_ = np.array([""] * n0, dtype=object)
    keep = np.ones(n0, bool)
    cols = {c: stream[c] for c in STREAM_COLS + ["on_trip", "session", "sub", "injected"]}
    if enabled:
        for camp in camps:
            ov = _inject(cfg, world, camp, stream)
            if ov["relabel"] is not None:
                label[ov["relabel"]] = 1
                typ[ov["relabel"]] = camp.typology
                cids_[ov["relabel"]] = camp.id
            if ov["suppress_after"] is not None:
                keep &= ~((stream["ts"] > ov["suppress_after"]) & (stream["injected"] == 0))
            if ov["events"] is not None:
                k = len(ov["events"]["ts"])
                for c in STREAM_COLS:
                    cols[c] = np.concatenate([cols[c], ov["events"][c]])
                cols["on_trip"] = np.concatenate([cols["on_trip"], np.zeros(k, int)])
                cols["session"] = np.concatenate([cols["session"], np.zeros(k, int)])
                cols["sub"] = np.concatenate([cols["sub"], np.zeros(k, int)])
                cols["injected"] = np.concatenate([cols["injected"], np.ones(k, int)])
                label = np.concatenate([label, np.ones(k, int)])
                typ = np.concatenate([typ, np.array([camp.typology] * k, object)])
                cids_ = np.concatenate([cids_, np.array([camp.id] * k, object)])
                keep = np.concatenate([keep, np.ones(k, bool)])
    order = np.argsort(cols["ts"], kind="stable")
    out = {c: v[order][keep[order]] for c, v in cols.items()}
    out["label_true"] = label[order][keep[order]]
    out["typology"] = typ[order][keep[order]]
    out["campaign_id"] = cids_[order][keep[order]]
    return out


# ---------------------------------------------------------------------------
# concepts: explicit running state over the customer's full history
# ---------------------------------------------------------------------------


class ConceptState:
    """Definition-of-record evaluator. `observe(i, row)` returns the concept
    vector at a decision and (if commit) folds the event into history."""

    def __init__(self, cust, cfg: GenConfig):
        self.home = cust.home
        self.known = set(cust.known_countries)
        self.signup = cust.signup_day
        self.ts = []                      # committed history timestamps
        self.countries, self.devices = set(), set()
        self.ips, self.merchants = set(), set()
        self.log_n, self.log_sum, self.log_sq = 0, 0.0, 0.0
        self.spend = deque()              # (ts, amount) trailing 10 days
        self.spend_sum = 0.0
        self.total_spend, self.first_ts = 0.0, None
        self.last_cp = None               # (ts, country) of last card-present event

    def observe(self, row: dict, commit: bool = True) -> dict:
        ts = row["ts"]
        amt = max(float(row["amount"]), 0.01)
        n_hist = len(self.ts)
        # trailing counts (including this event)
        lo_6m = bisect.bisect_right(self.ts, ts - 0.1 / 24.0)
        lo_1h = bisect.bisect_right(self.ts, ts - 2.0 / 24.0)
        lo_24 = bisect.bisect_right(self.ts, ts - 1.0)
        n_6min = n_hist - lo_6m + 1
        n_2h = n_hist - lo_1h + 1
        n_24h = n_hist - lo_24 + 1
        elapsed = max(ts - (self.first_ts if self.first_ts is not None else ts), 1.0)
        daily = (n_hist + 1) / max(elapsed, 7.0)
        # expanding log-amount stats (prior history only)
        if self.log_n >= 8:
            mu = self.log_sum / self.log_n
            sd = max(np.sqrt(max(self.log_sq / self.log_n - mu * mu, 1e-8)), 0.05)
            z = (np.log(amt) - mu) / sd
        else:
            z = 0.0
        # trailing 10d spend vs baseline
        while self.spend and self.spend[0][0] <= ts - 10.0:
            self.spend_sum -= self.spend.popleft()[1]
        spend_10d = self.spend_sum + amt
        base_daily_spend = self.total_spend / max(elapsed, 14.0)
        ramp = int(n_hist > 20 and spend_10d > 3.5 * 10.0 * max(base_daily_spend, 1.0)
                   and spend_10d > 400)
        imp = 0
        cp = row["channel"] != CHANNELS["CNP"]
        if cp and self.last_cp is not None:
            pt, pc = self.last_cp
            if pc != row["country"] and (ts - pt) * 24.0 < 3.0:
                imp = 1
        hour = (ts % 1.0) * 24.0
        c = {
            "card_not_present": int(row["channel"] == CHANNELS["CNP"]),
            "magstripe_fallback": int(row["entry"] == ENTRY["magstripe"]),
            "atm_withdrawal": int(row["channel"] == CHANNELS["ATM"]),
            "micro_amount": int(amt < 2.0),
            "round_amount": int(amt >= 10 and abs(amt - round(amt / 10) * 10) < 0.005),
            "amount_gt_500": int(amt > 500),
            "fenceable_mcc": int(row["mcc"] in FENCEABLE),
            "gift_card_mcc": int(row["mcc"] == MCC["giftcard"]),
            "crypto_mcc": int(row["mcc"] == MCC["crypto"]),
            "foreign_country": int(row["country"] != self.home),
            "night_local": int(hour < 5.0),
            "is_declined": int(row["decline"] != DECLINE["none"]),
            "do_not_honor": int(row["decline"] == DECLINE["dnh"]),
            "cvv_failure": int(row["cvv"] == CVV["fail"]),
            "avs_mismatch": int(row["avs"] == AVS["fail"]),
            "three_ds_failed": int(row["tds"] == TDS["fail"]),
            "pin_verified": int(row["pin"] == 1),
            "short_burst": int(n_2h >= 4),
            "rapid_fire": int(n_6min >= 3),
            "new_country": int(n_hist > 0 and row["country"] not in self.countries),
            "new_device": int(n_hist > 0 and row["device"] not in self.devices),
            "new_ip": int(n_hist > 0 and row["ip"] not in self.ips),
            "velocity_spike": int(n_24h >= max(6.0, 4.0 * daily)),
            "impossible_travel": imp,
            "new_merchant": int(n_hist > 0 and row["merchant"] not in self.merchants),
            "spend_ramp": ramp,
            "unusual_country": int(row["country"] not in self.known
                                   and row["country"] not in self.countries),
            "on_holiday": int(row.get("on_trip", 0) == 1),
            "account_young": int((ts - self.signup) < 90.0),
            "amount_z_extreme": int(z > 2.5),
        }
        if commit:
            self.ts.append(ts)
            if self.first_ts is None:
                self.first_ts = ts
            self.countries.add(row["country"])
            self.devices.add(row["device"])
            self.ips.add(row["ip"])
            self.merchants.add(row["merchant"])
            self.log_n += 1
            self.log_sum += np.log(amt)
            self.log_sq += np.log(amt) ** 2
            self.spend.append((ts, amt))
            self.spend_sum += amt
            self.total_spend += amt
            if cp:
                self.last_cp = (ts, row["country"])
        return c


def _row(ev: dict, i: int) -> dict:
    return {c: ev[c][i] for c in STREAM_COLS + ["on_trip"]}


def stream_concepts(ev: dict, cust, cfg: GenConfig) -> np.ndarray:
    n = len(ev["ts"])
    out = np.zeros((n, len(CONCEPT_NAMES)), dtype=np.int8)
    st = ConceptState(cust, cfg)
    for i in range(n):
        c = st.observe(_row(ev, i))
        out[i] = [c[k] for k in CONCEPT_NAMES]
    return out


def concepts_at_decision(clean_ev: dict, row: dict, cust, cfg: GenConfig) -> dict:
    """Concept values for `row` had the campaign never existed: clean history
    up to row['ts'] + the actual decision row (the paired counterfactual)."""
    st = ConceptState(cust, cfg)
    n = len(clean_ev["ts"])
    for i in range(n):
        if clean_ev["ts"][i] >= row["ts"]:
            break
        st.observe(_row(clean_ev, i))
    return st.observe(row, commit=False)


# ---------------------------------------------------------------------------
# top-level generation
# ---------------------------------------------------------------------------


@dataclass
class Dataset:
    events: "object"              # pandas DataFrame (all columns incl. GT)
    concepts: np.ndarray          # (n_events, K) int8, aligned with events rows
    concept_names: list
    cf_concepts: np.ndarray       # (n_events, K) int8; == concepts for legit rows
    world: World
    campaigns: list
    cfg: GenConfig

    def resimulate(self, cid: int, travel: bool = True, device_upgrade: bool = True,
                   campaigns: bool = True) -> dict:
        pools = _merchant_pools(self.world)
        s = _legit_stream(self.cfg, self.world, cid, pools,
                          travel=travel, device_upgrade=device_upgrade)
        camps = [c for c in self.campaigns if c.cid == cid]
        return apply_campaigns(self.cfg, self.world, cid, s, camps, enabled=campaigns)


def generate(cfg: GenConfig) -> Dataset:
    import pandas as pd

    world = build_world(cfg.seed, cfg.n_customers, cfg.n_merchants, cfg.days)
    pools = _merchant_pools(world)
    streams = {c.cid: _legit_stream(cfg, world, c.cid, pools) for c in world.customers}
    campaigns = plan_campaigns(cfg, world, streams)
    by_cid = {}
    for c in campaigns:
        by_cid.setdefault(c.cid, []).append(c)

    frames, conc, cf_conc = [], [], []
    for cust in world.customers:
        cid = cust.cid
        ev = apply_campaigns(cfg, world, cid, streams[cid], by_cid.get(cid, []))
        n = len(ev["ts"])
        if n == 0:
            continue
        C = stream_concepts(ev, cust, cfg)
        CF = C.copy()
        # paired counterfactual for fraud events (clean history + actual row);
        # first-party events are untouched draws -> cf == actual (delta 0).
        fraud_idx = np.where((ev["label_true"] == 1) & (ev["injected"] == 1))[0]
        if len(fraud_idx):
            clean = streams[cid]
            for i in fraud_idx:
                cvals = concepts_at_decision(clean, _row(ev, i), cust, cfg)
                CF[i] = [cvals[k] for k in CONCEPT_NAMES]
        dt = np.empty(n)
        dt[0] = FIRST_EVENT_DT_HOURS
        dt[1:] = np.minimum((ev["ts"][1:] - ev["ts"][:-1]) * 24.0, FIRST_EVENT_DT_HOURS)
        df = pd.DataFrame({c: ev[c] for c in STREAM_COLS})
        df["dt"] = dt
        df["hour"] = (ev["ts"] % 1.0) * 24.0
        df["customer_id"] = cid
        df["label_true"] = ev["label_true"]
        df["typology"] = np.where(ev["label_true"] == 1, ev["typology"], "legit")
        df["campaign_id"] = ev["campaign_id"]
        df["injected"] = ev["injected"]
        df["on_trip"] = ev["on_trip"]
        df["session"] = ev["session"]
        df["sub"] = ev["sub"]
        frames.append(df)
        conc.append(C)
        cf_conc.append(CF)

    events = pd.concat(frames, ignore_index=True)
    C = np.concatenate(conc)
    CF = np.concatenate(cf_conc)
    events["event_id"] = np.arange(len(events))

    # tiers and provenance
    typ = events["typology"].to_numpy()
    y = events["label_true"].to_numpy()
    tier = np.array(["0"] * len(events), dtype=object)
    prov = np.array(["none"] * len(events), dtype=object)
    t1_idx = [CONCEPT_NAMES.index(c) for c in _TIER1_CONCEPTS]
    anom = C[:, t1_idx].any(axis=1)
    tier[(y == 0) & anom] = "1"
    for t, tr in TIER.items():
        tier[typ == t] = tr
        prov[typ == t] = PROVENANCE[t]
    events["tier"] = tier
    events["provenance"] = prov

    # labels: chargeback delay, censoring at the end of the window, noise
    r_lab = key_rng(cfg.seed, "labels")
    n = len(events)
    delay = r_lab.gamma(cfg.report_delay_shape, cfg.report_delay_scale, n)
    u_rep = r_lab.random(n)
    u_fp = r_lab.random(n)
    reported = (y == 1) & (u_rep >= cfg.unreported_fraud)
    reported |= (y == 0) & (u_fp < cfg.false_chargeback)     # erroneous chargebacks
    report_day = np.where(reported, events["ts"].to_numpy() + delay, np.nan)
    events["report_day"] = report_day
    events["label_reported"] = (reported & (report_day <= cfg.days)).astype(int)

    return Dataset(events=events, concepts=C, concept_names=CONCEPT_NAMES,
                   cf_concepts=CF, world=world, campaigns=campaigns, cfg=cfg)
