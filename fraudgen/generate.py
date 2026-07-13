"""Synthetic transaction sequences with planted fraud typologies.

Each sample is a fixed-length window of a customer's recent transactions ending
at a **decision event** (the transaction being scored). Legitimate windows are
drawn from a customer's behavioral archetype; a configurable fraction are
hijacked by a fraud **typology** that rewrites the decision event (and, for
burst typologies, its recent history).

For every event we compute **concepts** (level 0 row predicates, level 1
behavioral/window concepts, level 2 typology concepts) and, for fraud events,
the **defining concept set** of the typology — the per-event attribution ground
truth ("why is this fraud"). Legitimate look-alikes (bursts without fraud,
travel without fraud) are planted at quotas so concepts are decorrelated from
the label — without this every concept detector is secretly a fraud detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rng import key_rng

# categorical codes
CHANNELS = {"POS": 0, "CNP": 1, "ATM": 2}
N_COUNTRIES = 8
# MCC classes: 0 grocery,1 fuel,2 restaurant,3 electronics,4 giftcard,5 gambling,6 travel,7 misc
FENCEABLE_MCC = {3, 4, 5}


@dataclass
class GenConfig:
    n_sequences: int = 6000
    seq_len: int = 16
    seed: int = 0
    fraud_rate: float = 0.18            # fraction of windows with a fraud decision event
    # decorrelated-control quotas (legit windows that look like a concept)
    legit_burst_rate: float = 0.12      # legit shopping sessions
    legit_travel_rate: float = 0.22     # travel episodes (raise foreign/unusual country)
    # typology mix among fraud windows
    typ_mix: dict = field(default_factory=lambda: {
        "card_testing": 0.34, "foreign_cashout": 0.34,
        "account_takeover": 0.20, "first_party": 0.12})


CONCEPT_LEVELS = {
    # level 0 — identity / row concepts
    "card_not_present": 0, "amount_gt_500": 0, "atm_withdrawal": 0,
    "foreign_country": 0, "micro_amount": 0, "fenceable_mcc": 0, "is_declined": 0,
    # level 1 — behavioral / window concepts
    "short_burst": 1, "on_holiday": 1, "unusual_country": 1, "new_device": 1,
    # level 2 — typology concepts
    "card_testing": 2, "foreign_cashout": 2, "account_takeover": 2, "first_party": 2,
}
CONCEPT_NAMES = list(CONCEPT_LEVELS)

# per-typology defining concepts = per-event attribution ground truth
TYPOLOGY_DEFINING = {
    "card_testing": ["short_burst", "micro_amount", "card_not_present"],
    "foreign_cashout": ["foreign_country", "amount_gt_500", "unusual_country", "fenceable_mcc"],
    "account_takeover": ["new_device", "amount_gt_500", "unusual_country"],
    "first_party": [],                  # behaviorally normal -> Bayes floor
}


@dataclass
class FraudData:
    numeric: dict           # name -> (N, T) float
    categorical: dict       # name -> (N, T) int
    concepts: np.ndarray    # (N, K) hard concept values at decision point
    concept_names: list
    y: np.ndarray           # (N,) fraud label at decision point
    typology: np.ndarray    # (N,) str typology or "legit"
    attribution_gt: np.ndarray   # (N, K) 1 where concept defines this event's fraud
    home_country: np.ndarray     # (N,) per-sequence home country
    cfg: GenConfig


# ---------------------------------------------------------------------------
# legit stream for one window
# ---------------------------------------------------------------------------


def _legit_window(rng, T, home, archetype):
    """Return dict of per-event fields for a legitimate window."""
    amount = rng.lognormal(mean=archetype["amt_mean"], sigma=archetype["amt_sigma"], size=T)
    dt = rng.exponential(scale=archetype["dt_scale"], size=T)
    channel = rng.choice([0, 1, 2], size=T, p=archetype["chan_p"])
    mcc = rng.choice(np.arange(8), size=T, p=archetype["mcc_p"])
    country = np.full(T, home)
    device = np.zeros(T, dtype=int)                 # 0 = known device
    declined = (rng.random(T) < 0.03).astype(int)
    return dict(amount=amount, dt=dt, channel=channel, mcc=mcc,
                country=country, device=device, declined=declined,
                on_trip=np.zeros(T, int))


def _apply_travel(rng, w, home):
    """A sticky trailing travel episode: foreign country for the tail."""
    T = len(w["amount"])
    start = rng.integers(0, max(1, T - 3))
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["country"][start:] = dest
    w["on_trip"][start:] = 1
    return w


def _apply_burst(rng, w):
    """A trailing shopping session: several small, rapid events."""
    T = len(w["amount"])
    k = rng.integers(3, 6)
    w["dt"][-k:] = rng.exponential(0.15, size=k)
    w["amount"][-k:] = rng.lognormal(2.5, 0.5, size=k)
    return w


# ---------------------------------------------------------------------------
# typologies (rewrite the decision event + recent history)
# ---------------------------------------------------------------------------


def _typ_card_testing(rng, w, home):
    T = len(w["amount"])
    k = rng.integers(3, 6)
    w["dt"][-k:] = rng.exponential(0.08, size=k)           # rapid
    w["amount"][-k:] = rng.uniform(0.5, 2.0, size=k)       # micro
    w["channel"][-k:] = CHANNELS["CNP"]
    w["declined"][-k:-1] = (rng.random(k - 1) < 0.6).astype(int)
    w["mcc"][-1] = rng.choice(list(FENCEABLE_MCC))
    return w


def _typ_foreign_cashout(rng, w, home):
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["country"][-1] = dest
    w["amount"][-1] = rng.lognormal(6.5, 0.4)              # large
    w["mcc"][-1] = rng.choice(list(FENCEABLE_MCC))
    w["channel"][-1] = rng.choice([CHANNELS["POS"], CHANNELS["CNP"]])
    return w


def _typ_account_takeover(rng, w, home):
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["device"][-1] = 1                                    # new device
    w["country"][-1] = dest
    w["amount"][-1] = rng.lognormal(6.2, 0.5)
    return w


def _typ_first_party(rng, w, home):
    # behaviorally normal: leave the legit decision event essentially as-is
    return w


TYPOLOGY_FN = {
    "card_testing": _typ_card_testing, "foreign_cashout": _typ_foreign_cashout,
    "account_takeover": _typ_account_takeover, "first_party": _typ_first_party,
}


# ---------------------------------------------------------------------------
# concepts (computed at the decision point with history)
# ---------------------------------------------------------------------------


def _concepts_for_window(w, home):
    T = len(w["amount"])
    d = -1
    amount, dt = w["amount"], w["dt"]
    chan, mcc, country = w["channel"], w["mcc"], w["country"]
    dev, decl = w["device"], w["declined"]

    burst = int((dt[-5:] < 0.25).sum() >= 3)
    on_holiday = int(w["on_trip"][d] == 1)
    hist_countries = set(country[:d].tolist())
    unusual_country = int(country[d] not in hist_countries) if T > 1 else 0
    new_device = int(dev[d] == 1)

    c = {
        "card_not_present": int(chan[d] == CHANNELS["CNP"]),
        "amount_gt_500": int(amount[d] > 500),
        "atm_withdrawal": int(chan[d] == CHANNELS["ATM"]),
        "foreign_country": int(country[d] != home),
        "micro_amount": int(amount[d] < 2.0),
        "fenceable_mcc": int(mcc[d] in FENCEABLE_MCC),
        "is_declined": int(decl[d] == 1),
        "short_burst": burst,
        "on_holiday": on_holiday,
        "unusual_country": unusual_country,
        "new_device": new_device,
        # level-2 typology concepts filled by the generator (known truth)
        "card_testing": 0, "foreign_cashout": 0, "account_takeover": 0, "first_party": 0,
    }
    return c


ARCHETYPES = [
    dict(amt_mean=3.4, amt_sigma=1.0, dt_scale=1.2, chan_p=[0.6, 0.3, 0.1],
         mcc_p=[0.28, 0.15, 0.2, 0.08, 0.04, 0.02, 0.05, 0.18]),
    dict(amt_mean=4.0, amt_sigma=1.2, dt_scale=0.8, chan_p=[0.3, 0.6, 0.1],
         mcc_p=[0.15, 0.1, 0.15, 0.15, 0.05, 0.03, 0.12, 0.25]),
    dict(amt_mean=2.9, amt_sigma=0.9, dt_scale=1.6, chan_p=[0.75, 0.15, 0.1],
         mcc_p=[0.35, 0.2, 0.18, 0.05, 0.02, 0.01, 0.04, 0.15]),
]


def generate(cfg: GenConfig) -> FraudData:
    N, T = cfg.n_sequences, cfg.seq_len
    K = len(CONCEPT_NAMES)
    numeric = {k: np.zeros((N, T)) for k in ("amount", "dt")}
    categorical = {k: np.zeros((N, T), dtype=int) for k in ("channel", "mcc", "country", "device", "declined")}
    C = np.zeros((N, K), dtype=int)
    y = np.zeros(N, dtype=int)
    typ = np.array(["legit"] * N, dtype=object)
    attr = np.zeros((N, K), dtype=int)
    homes = np.zeros(N, dtype=int)

    typ_names = list(cfg.typ_mix)
    typ_p = np.array([cfg.typ_mix[t] for t in typ_names])
    typ_p = typ_p / typ_p.sum()

    for i in range(N):
        rng = key_rng(cfg.seed, "seq", i)
        arch = ARCHETYPES[rng.integers(len(ARCHETYPES))]
        home = int(rng.integers(N_COUNTRIES))
        homes[i] = home
        w = _legit_window(rng, T, home, arch)

        r = rng.random()
        is_fraud = r < cfg.fraud_rate
        # decorrelated legit controls (applied to non-fraud windows)
        if not is_fraud:
            if rng.random() < cfg.legit_travel_rate:
                w = _apply_travel(rng, w, home)
            if rng.random() < cfg.legit_burst_rate:
                w = _apply_burst(rng, w)

        this_typ = None
        if is_fraud:
            this_typ = typ_names[rng.choice(len(typ_names), p=typ_p)]
            # some fraud rides on top of a travel episode (realistic confounder)
            if this_typ in ("foreign_cashout", "account_takeover") and rng.random() < 0.5:
                w = _apply_travel(rng, w, home)
            w = TYPOLOGY_FN[this_typ](rng, w, home)

        c = _concepts_for_window(w, home)
        if this_typ is not None:
            c[this_typ] = 1
            for dc in TYPOLOGY_DEFINING[this_typ]:
                attr[i, CONCEPT_NAMES.index(dc)] = 1
            y[i] = 1
            typ[i] = this_typ

        for k in ("amount", "dt"):
            numeric[k][i] = w[k]
        for k in ("channel", "mcc", "country", "device", "declined"):
            categorical[k][i] = w[k]
        C[i] = [c[n] for n in CONCEPT_NAMES]

    return FraudData(numeric=numeric, categorical=categorical, concepts=C,
                     concept_names=CONCEPT_NAMES, y=y, typology=typ,
                     attribution_gt=attr, home_country=homes, cfg=cfg)
