"""The latent world: customers and merchants with persistent behavioral state.

Everything here is generated with :func:`fraudgen.rng.key_rng`-keyed draws so the
world is reproducible independently of stream generation, and any customer's
stream can be re-simulated in isolation (the substrate ``resimulate`` needs).

Units of record (documented once, used everywhere):
  * timestamps ``ts`` are **days** (float) from the start of the data window;
  * ``dt`` (in the event schema) is **hours** since the customer's previous event;
  * ``hour`` is derived from ``ts`` (``(ts % 1) * 24``), so clock time and
    inter-arrival times are always coherent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rng import key_rng

# ---- categorical code books -------------------------------------------------
CHANNELS = {"POS": 0, "CNP": 1, "ATM": 2}
ENTRY = {"chip": 0, "contactless": 1, "magstripe": 2, "cnp": 3}
MCC = {"grocery": 0, "fuel": 1, "restaurant": 2, "electronics": 3, "giftcard": 4,
       "crypto": 5, "gambling": 6, "travel": 7, "cash": 8, "misc": 9}
FENCEABLE = {MCC["electronics"], MCC["gambling"]}
CVV = {"na": 0, "pass": 1, "fail": 2}
AVS = {"na": 0, "pass": 1, "fail": 2}
TDS = {"na": 0, "frictionless": 1, "pass": 2, "fail": 3}
DECLINE = {"none": 0, "nsf": 1, "dnh": 2, "verification": 3, "other": 4}
N_COUNTRIES = 8

# per-MCC lognormal amount parameters (mean of log-amount, sigma)
MCC_AMOUNT = {
    MCC["grocery"]: (3.6, 0.55), MCC["fuel"]: (3.8, 0.35), MCC["restaurant"]: (3.2, 0.65),
    MCC["electronics"]: (4.9, 0.90), MCC["giftcard"]: (3.4, 0.70), MCC["crypto"]: (4.6, 0.95),
    MCC["gambling"]: (3.9, 0.95), MCC["travel"]: (5.3, 0.80), MCC["cash"]: (5.0, 0.55),
    MCC["misc"]: (3.5, 0.80),
}

ARCHETYPES = [
    # urban commuter: POS-heavy, daytime
    dict(rate=0.55, spend=1.0, chan_cnp=0.25, atm=0.05, travel_trips_yr=1.2,
         mcc_p=[.24, .13, .20, .05, .02, .01, .02, .04, 0, .29], active=(7, 22), night=0.02),
    # online-heavy: CNP, evenings
    dict(rate=0.70, spend=1.15, chan_cnp=0.62, atm=0.02, travel_trips_yr=1.6,
         mcc_p=[.12, .05, .14, .13, .05, .05, .05, .09, 0, .32], active=(9, 24), night=0.05),
    # family shopper: grocery/fuel, light nights
    dict(rate=0.80, spend=1.05, chan_cnp=0.20, atm=0.06, travel_trips_yr=0.8,
         mcc_p=[.33, .18, .14, .04, .02, .01, .01, .03, 0, .24], active=(6, 21), night=0.01),
    # light / cash-adjacent user
    dict(rate=0.22, spend=0.7, chan_cnp=0.18, atm=0.12, travel_trips_yr=0.4,
         mcc_p=[.28, .12, .16, .03, .02, .01, .02, .02, 0, .34], active=(8, 21), night=0.02),
]


@dataclass
class Merchants:
    """Column arrays for the merchant catalog (index = merchant_id)."""
    mcc: np.ndarray
    country: np.ndarray
    online: np.ndarray           # bool: accepts CNP
    birth_day: np.ndarray        # day the merchant first exists (<0 = pre-window)
    popularity: np.ndarray       # Zipf weights (unnormalized)
    ticket_shift: np.ndarray     # per-merchant log-amount offset
    is_atm: np.ndarray

    @property
    def n(self) -> int:
        return len(self.mcc)


@dataclass
class Customer:
    cid: int
    archetype: int
    home: int
    known_countries: tuple      # countries that are *not* unusual for this customer
    signup_day: float           # negative = account existed before the window
    habit_merchants: np.ndarray
    subscriptions: list         # (merchant_id, period_days, phase_day, amount)
    payday: int                 # day-of-month
    n_devices: int              # devices owned at window start


@dataclass
class World:
    customers: list
    merchants: Merchants
    seed: int


def build_merchants(seed: int, n_merchants: int, days: float) -> Merchants:
    rng = key_rng(seed, "world", "merchants")
    n = n_merchants
    mcc_pool = [MCC["grocery"], MCC["fuel"], MCC["restaurant"], MCC["electronics"],
                MCC["giftcard"], MCC["crypto"], MCC["gambling"], MCC["travel"], MCC["misc"]]
    mcc_w = np.array([.20, .10, .22, .08, .05, .03, .04, .06, .22])
    mcc = rng.choice(mcc_pool, size=n, p=mcc_w / mcc_w.sum())
    country = rng.integers(0, N_COUNTRIES, size=n)
    online = (rng.random(n) < np.where(np.isin(mcc, [MCC["giftcard"], MCC["crypto"],
                                                     MCC["gambling"], MCC["travel"]]), 0.85, 0.35))
    # Zipf popularity over a random permutation of ranks (so id != rank)
    ranks = rng.permutation(n) + 1
    popularity = 1.0 / ranks.astype(float)
    # ~12% of merchants are born inside the window ("fresh" — where fraud likes to cash out)
    birth = np.where(rng.random(n) < 0.12, rng.uniform(0, days * 0.9, size=n), -365.0)
    ticket = rng.normal(0.0, 0.25, size=n)
    is_atm = np.zeros(n, dtype=bool)

    # ATM pseudo-merchants: a few per country, always old, never online
    n_atm = 3 * N_COUNTRIES
    mcc = np.concatenate([mcc, np.full(n_atm, MCC["cash"])])
    country = np.concatenate([country, np.repeat(np.arange(N_COUNTRIES), 3)])
    online = np.concatenate([online, np.zeros(n_atm, bool)])
    popularity = np.concatenate([popularity, np.full(n_atm, popularity.mean())])
    birth = np.concatenate([birth, np.full(n_atm, -365.0)])
    ticket = np.concatenate([ticket, np.zeros(n_atm)])
    is_atm = np.concatenate([is_atm, np.ones(n_atm, bool)])
    return Merchants(mcc=mcc, country=country, online=online, birth_day=birth,
                     popularity=popularity, ticket_shift=ticket, is_atm=is_atm)


def build_customers(seed: int, n_customers: int, merchants: Merchants, days: float) -> list:
    customers = []
    # pre-index merchant pools once
    for cid in range(n_customers):
        rng = key_rng(seed, "world", "cust", cid)
        a = int(rng.integers(len(ARCHETYPES)))
        home = int(rng.integers(N_COUNTRIES))
        known = {home}
        for _ in range(int(rng.random() < 0.35) + int(rng.random() < 0.10)):
            known.add(int((home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES))
        signup = float(-rng.uniform(30, 2000)) if rng.random() > 0.18 else float(rng.uniform(0, days * 0.6))
        # habit merchants: domestic, popularity-weighted, non-ATM
        dom = np.where((merchants.country == home) & ~merchants.is_atm
                       & (merchants.birth_day < 0))[0]
        w = merchants.popularity[dom]
        k = int(rng.integers(3, 8))
        habit = rng.choice(dom, size=min(k, len(dom)), replace=False, p=w / w.sum())
        # subscriptions: online, fixed period & amount
        subs = []
        onl = np.where(merchants.online & (merchants.birth_day < 0))[0]
        for _ in range(int(rng.integers(0, 4))):
            m = int(rng.choice(onl))
            period = float(rng.choice([7.0, 30.0, 30.0, 30.0]))
            subs.append((m, period, float(rng.uniform(0, period)),
                         float(np.round(rng.uniform(4, 40), 2) - 0.01)))
        customers.append(Customer(
            cid=cid, archetype=a, home=home, known_countries=tuple(sorted(known)),
            signup_day=signup, habit_merchants=habit, subscriptions=subs,
            payday=int(rng.integers(1, 29)),
            n_devices=1 + int(rng.random() < 0.45) + int(rng.random() < 0.2)))
    return customers


def build_world(seed: int, n_customers: int, n_merchants: int, days: float) -> World:
    merchants = build_merchants(seed, n_merchants, days)
    customers = build_customers(seed, n_customers, merchants, days)
    return World(customers=customers, merchants=merchants, seed=seed)
