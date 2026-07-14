"""Synthetic transaction sequences with planted fraud typologies (v2).

v2 implements a phase-1 slice of the domain-concepts taxonomy: a richer event
schema including the **verification signals** (CVV / AVS / 3-D Secure / PIN /
decline codes) that are the strongest real-world fraud features, ~28 concepts
across levels L0 (row), L1 (window) and L2 (entity/latent), each with a **target
correlation band** and a legitimate generative pathway that keeps it there, and
seven fraud typologies each carrying a defining concept set (the per-event
attribution ground truth).

Each sample is a fixed-length window of a customer's recent transactions ending
at a decision event. A window is either legitimate (with innocent behaviors —
travel, shopping sessions, device upgrades, first trips — planted at quotas) or
hijacked by a typology that rewrites the decision event and its recent history.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rng import key_rng

# ---- categorical code books ------------------------------------------------
CHANNELS = {"POS": 0, "CNP": 1, "ATM": 2}
ENTRY = {"chip": 0, "contactless": 1, "magstripe": 2, "cnp": 3}
# MCC classes
MCC = {"grocery": 0, "fuel": 1, "restaurant": 2, "electronics": 3, "giftcard": 4,
       "crypto": 5, "gambling": 6, "travel": 7, "misc": 8}
FENCEABLE = {MCC["electronics"], MCC["gambling"]}
CVV = {"na": 0, "pass": 1, "fail": 2}
AVS = {"na": 0, "pass": 1, "fail": 2}
TDS = {"na": 0, "frictionless": 1, "pass": 2, "fail": 3}
DECLINE = {"none": 0, "nsf": 1, "dnh": 2, "other": 3}
N_COUNTRIES = 8
N_DEVICES = 4      # per-window device id space (0 = primary)
N_IPS = 6

# ---- concept catalog (feature concepts graded by attribution) --------------
CONCEPT_LEVELS = {
    # L0 — row
    "card_not_present": 0, "magstripe_fallback": 0, "atm_withdrawal": 0,
    "micro_amount": 0, "round_amount": 0, "amount_gt_500": 0, "fenceable_mcc": 0,
    "gift_card_mcc": 0, "crypto_mcc": 0, "foreign_country": 0, "night_local": 0,
    "is_declined": 0, "do_not_honor": 0, "cvv_failure": 0, "avs_mismatch": 0,
    "three_ds_failed": 0, "pin_verified": 0,
    # L1 — window
    "short_burst": 1, "rapid_fire": 1, "new_country": 1, "new_device": 1,
    "new_ip_subnet": 1, "velocity_spike": 1, "impossible_travel": 1,
    # L2 — entity / latent
    "unusual_country": 2, "on_holiday": 2, "account_young": 2, "amount_z_extreme": 2,
}
CONCEPT_NAMES = list(CONCEPT_LEVELS)

# target |corr(concept, fraud)| bands (spec; validation reports realized values)
CORR_BANDS = {
    "card_not_present": (0.10, 0.20), "magstripe_fallback": (0.20, 0.35),
    "atm_withdrawal": (0.00, 0.12), "micro_amount": (0.15, 0.30),
    "round_amount": (0.00, 0.12), "amount_gt_500": (0.10, 0.28),
    "fenceable_mcc": (0.03, 0.25), "gift_card_mcc": (0.10, 0.30),
    "crypto_mcc": (0.10, 0.28), "foreign_country": (0.10, 0.28),
    "night_local": (0.00, 0.15), "is_declined": (0.03, 0.25),
    "do_not_honor": (0.15, 0.35), "cvv_failure": (0.30, 0.55),
    "avs_mismatch": (0.20, 0.42), "three_ds_failed": (0.25, 0.48),
    "pin_verified": (0.00, 0.15), "short_burst": (0.08, 0.25),
    "rapid_fire": (0.25, 0.50), "new_country": (0.12, 0.32),
    "new_device": (0.18, 0.40), "new_ip_subnet": (0.15, 0.35),
    "velocity_spike": (0.12, 0.32), "impossible_travel": (0.15, 0.45),
    "unusual_country": (0.25, 0.50), "on_holiday": (0.00, 0.15),
    "account_young": (0.00, 0.15), "amount_z_extreme": (0.18, 0.42),
}
# impossible_travel is a rare, near-pure signal: point-biserial correlation is
# capped by its low prevalence, so the band is modest even though its precision
# (P(fraud | concept)) is very high — validation reports both.

# Declarative concept -> input-cell dependencies: which (field, scope) cells the
# concept's definition of record actually reads. Scopes: "decision" (last event),
# "window:k" (trailing k events incl. decision), "history" (all events before the
# decision), "all". This is the ground truth for input-level heatmaps: a faithful
# input->concept attribution should concentrate on exactly these cells.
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
    "pin_verified": [("pin", "decision"), ("channel", "decision"), ("entry", "decision")],
    "short_burst": [("dt", "window:6")],
    "rapid_fire": [("dt", "window:4")],
    "new_country": [("country", "decision"), ("country", "history")],
    "new_device": [("device", "decision"), ("device", "history")],
    "new_ip_subnet": [("ip", "decision"), ("ip", "history")],
    "velocity_spike": [("dt", "window:3")],
    "impossible_travel": [("country", "window:2"), ("dt", "decision"), ("channel", "decision")],
    "unusual_country": [("country", "decision")],
    # on_holiday is a latent; its observable footprint is the foreign-country run
    "on_holiday": [("country", "window:4")],
    "account_young": [],                     # pure entity metadata, no cell reads
    "amount_z_extreme": [("amount", "decision"), ("amount", "history")],
}

TYPOLOGY_DEFINING = {
    "card_testing": ["rapid_fire", "micro_amount", "card_not_present", "cvv_failure"],
    "enumeration_attack": ["rapid_fire", "micro_amount", "cvv_failure", "card_not_present"],
    "stolen_card_cnp": ["card_not_present", "amount_gt_500", "unusual_country", "fenceable_mcc"],
    "account_takeover": ["new_device", "new_ip_subnet", "unusual_country", "amount_gt_500"],
    "counterfeit_pos": ["magstripe_fallback", "impossible_travel", "foreign_country"],
    "lost_stolen_pos": ["atm_withdrawal", "velocity_spike", "amount_gt_500"],
    "first_party": [],
}


@dataclass
class GenConfig:
    n_sequences: int = 8000
    seq_len: int = 24
    seed: int = 0
    fraud_rate: float = 0.16
    # legit-pathway quotas (the innocent twins that keep concepts decorrelated)
    legit_travel_rate: float = 0.20
    legit_burst_rate: float = 0.22
    legit_device_upgrade_rate: float = 0.06
    legit_new_country_rate: float = 0.14
    legit_night_rate: float = 0.14
    legit_nsf_rate: float = 0.06
    legit_micro_rate: float = 0.12        # parking, vending, app trials
    legit_bigticket_rate: float = 0.07    # electronics/travel big purchases
    typ_mix: dict = field(default_factory=lambda: {
        "card_testing": 0.18, "enumeration_attack": 0.13, "stolen_card_cnp": 0.18,
        "account_takeover": 0.15, "counterfeit_pos": 0.18, "lost_stolen_pos": 0.10,
        "first_party": 0.08})


@dataclass
class FraudData:
    numeric: dict
    categorical: dict
    concepts: np.ndarray
    concept_names: list
    y: np.ndarray
    typology: np.ndarray
    attribution_gt: np.ndarray
    home_country: np.ndarray
    cfg: GenConfig


ARCHETYPES = [
    dict(amt_mean=3.4, amt_sigma=1.0, dt_scale=1.2, chan_p=[0.62, 0.30, 0.08],
         mcc_p=[.26, .14, .18, .07, .03, .02, .03, .05, .22], active_hours=(7, 22)),
    dict(amt_mean=3.9, amt_sigma=1.15, dt_scale=0.9, chan_p=[0.32, 0.60, 0.08],
         mcc_p=[.13, .08, .13, .13, .04, .05, .05, .12, .27], active_hours=(9, 24)),
    dict(amt_mean=2.9, amt_sigma=0.9, dt_scale=1.6, chan_p=[0.74, 0.14, 0.12],
         mcc_p=[.34, .20, .16, .04, .02, .01, .02, .04, .17], active_hours=(6, 20)),
]


# ---------------------------------------------------------------------------
# legit window
# ---------------------------------------------------------------------------


def _entry_for_channel(rng, chan, T):
    em = np.empty(T, dtype=int)
    for t in range(T):
        if chan[t] == CHANNELS["CNP"]:
            em[t] = ENTRY["cnp"]
        elif chan[t] == CHANNELS["ATM"]:
            em[t] = ENTRY["chip"]
        else:  # POS: mostly chip/contactless
            em[t] = rng.choice([ENTRY["chip"], ENTRY["contactless"]], p=[0.55, 0.45])
    return em


def _legit_window(rng, T, home, arch):
    amount = rng.lognormal(arch["amt_mean"], arch["amt_sigma"], size=T)
    dt = rng.exponential(arch["dt_scale"], size=T)
    chan = rng.choice([0, 1, 2], size=T, p=arch["chan_p"])
    mcc = rng.choice(np.arange(9), size=T, p=arch["mcc_p"])
    entry = _entry_for_channel(rng, chan, T)
    lo, hi = arch["active_hours"]
    hour = rng.integers(lo, hi, size=T) % 24
    country = np.full(T, home)
    device = np.zeros(T, dtype=int)
    ip = np.zeros(T, dtype=int)
    cvv = np.where(chan == CHANNELS["CNP"], CVV["pass"], CVV["na"])
    avs = np.where(chan == CHANNELS["CNP"], AVS["pass"], AVS["na"])
    tds = np.where(chan == CHANNELS["CNP"],
                   rng.choice([TDS["frictionless"], TDS["pass"]], size=T, p=[0.7, 0.3]), TDS["na"])
    pin = ((chan == CHANNELS["POS"]) & (entry == ENTRY["chip"])).astype(int)
    decline = np.zeros(T, dtype=int)
    return dict(amount=amount, dt=dt, channel=chan, entry=entry, mcc=mcc, hour=hour,
                country=country, device=device, ip=ip, cvv=cvv, avs=avs, tds=tds,
                pin=pin, decline=decline, on_trip=np.zeros(T, int))


def _apply_travel(rng, w, home):
    T = len(w["amount"])
    start = rng.integers(0, max(1, T - 3))
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["country"][start:] = dest
    w["on_trip"][start:] = 1
    return w


def _apply_burst(rng, w):
    k = int(rng.integers(3, 6))
    w["dt"][-k:] = rng.exponential(0.10, size=k)      # a real shopping session
    return w


def _apply_legit_micro(rng, w):
    w["amount"][-1] = rng.uniform(0.4, 1.9)           # parking / vending / trial
    return w


def _apply_legit_bigticket(rng, w):
    w["amount"][-1] = rng.lognormal(6.6, 0.4)         # electronics / travel
    w["mcc"][-1] = rng.choice([MCC["electronics"], MCC["travel"]])
    return w


def _apply_device_upgrade(rng, w):
    # a genuine new device from some point onward (phone upgrade)
    T = len(w["amount"])
    start = rng.integers(max(1, T - 4), T)
    w["device"][start:] = 1
    w["ip"][start:] = rng.integers(1, N_IPS)
    return w


def _apply_new_country_trip(rng, w, home):
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["country"][-1] = dest
    return w


def _apply_night(rng, w):
    w["hour"][-rng.integers(1, 4):] = rng.integers(0, 5)
    return w


def _apply_nsf(rng, w):
    # mostly insufficient funds; occasionally an issuer risk-rule "do not honor"
    w["decline"][-1] = DECLINE["dnh"] if rng.random() < 0.35 else DECLINE["nsf"]
    return w


# ---------------------------------------------------------------------------
# typologies
# ---------------------------------------------------------------------------


def _typ_card_testing(rng, w, home):
    k = int(rng.integers(3, 6))
    w["dt"][-k:] = rng.exponential(0.02, size=k)          # rapid-fire (<60s)
    w["amount"][-k:] = rng.uniform(0.5, 1.9, size=k)      # micro
    w["channel"][-k:] = CHANNELS["CNP"]
    w["entry"][-k:] = ENTRY["cnp"]
    w["cvv"][-k:] = np.where(rng.random(k) < 0.7, CVV["fail"], CVV["pass"])
    w["decline"][-k:] = np.where(rng.random(k) < 0.5, DECLINE["dnh"], DECLINE["none"])
    return w


def _typ_enumeration(rng, w, home):
    # BIN attack: like card testing but hammering one merchant category (giftcard/crypto)
    k = int(rng.integers(4, 7))
    w["dt"][-k:] = rng.exponential(0.015, size=k)
    w["amount"][-k:] = rng.uniform(0.5, 1.5, size=k)
    w["channel"][-k:] = CHANNELS["CNP"]
    w["entry"][-k:] = ENTRY["cnp"]
    w["mcc"][-k:] = rng.choice([MCC["giftcard"], MCC["crypto"]])
    w["cvv"][-k:] = np.where(rng.random(k) < 0.8, CVV["fail"], CVV["pass"])
    return w


def _typ_stolen_card_cnp(rng, w, home):
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["country"][-1] = dest
    w["amount"][-1] = rng.lognormal(6.6, 0.4)
    w["channel"][-1] = CHANNELS["CNP"]
    w["entry"][-1] = ENTRY["cnp"]
    w["mcc"][-1] = rng.choice(list(FENCEABLE) + [MCC["giftcard"]])
    w["cvv"][-1] = CVV["pass"]
    w["avs"][-1] = np.where(rng.random() < 0.5, AVS["fail"], AVS["pass"])
    return w


def _typ_account_takeover(rng, w, home):
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["device"][-1] = rng.integers(1, N_DEVICES)
    w["ip"][-1] = rng.integers(1, N_IPS)
    w["country"][-1] = dest
    w["amount"][-1] = rng.lognormal(6.3, 0.5)
    w["channel"][-1] = CHANNELS["CNP"]
    w["entry"][-1] = ENTRY["cnp"]
    w["tds"][-1] = np.where(rng.random() < 0.6, TDS["fail"], TDS["pass"])
    w["avs"][-1] = np.where(rng.random() < 0.5, AVS["fail"], AVS["pass"])
    return w


def _typ_counterfeit_pos(rng, w, home):
    # cloned card used abroad, magstripe, impossible travel from prior POS
    dest = (home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES
    w["channel"][-1] = CHANNELS["POS"]
    w["entry"][-1] = ENTRY["magstripe"]
    w["country"][-1] = dest
    w["dt"][-1] = rng.exponential(0.05)          # far country, tiny gap -> impossible
    w["amount"][-1] = rng.lognormal(5.6, 0.6)
    w["pin"][-1] = 0
    return w


def _typ_lost_stolen_pos(rng, w, home):
    w["channel"][-1] = CHANNELS["ATM"]
    w["entry"][-1] = ENTRY["chip"]
    w["amount"][-1] = rng.lognormal(6.0, 0.4)
    w["dt"][-3:] = rng.exponential(0.1, size=3)   # velocity spike
    w["hour"][-1] = rng.integers(0, 5)
    return w


def _typ_first_party(rng, w, home):
    return w


TYPOLOGY_FN = {
    "card_testing": _typ_card_testing, "enumeration_attack": _typ_enumeration,
    "stolen_card_cnp": _typ_stolen_card_cnp, "account_takeover": _typ_account_takeover,
    "counterfeit_pos": _typ_counterfeit_pos, "lost_stolen_pos": _typ_lost_stolen_pos,
    "first_party": _typ_first_party,
}


# ---------------------------------------------------------------------------
# concepts at the decision point
# ---------------------------------------------------------------------------


def _concepts(w, home, known_countries, acct_young):
    T = len(w["amount"])
    d = -1
    amt, dt = w["amount"], w["dt"]
    chan, entry, mcc, country = w["channel"], w["entry"], w["mcc"], w["country"]
    dev, ip, hour = w["device"], w["ip"], w["hour"]

    # window history baselines
    hist_amt = amt[:d]
    amt_mean = hist_amt.mean() if len(hist_amt) else amt[d]
    amt_std = hist_amt.std() + 1e-6
    z = (amt[d] - amt_mean) / amt_std
    win = 6
    burst_ct = int((dt[-win:] < 0.25).sum())
    rapid = int((dt[-4:] < 0.05).sum() >= 3)
    # impossible travel: last two POS events, country change with tiny gap
    imp = 0
    if T >= 2 and country[d] != country[d - 1] and dt[d] < 0.1 and chan[d] == CHANNELS["POS"]:
        imp = 1
    hist_ct = country[:d]
    hist_dev = dev[:d]
    hist_ip = ip[:d]

    c = {
        "card_not_present": int(chan[d] == CHANNELS["CNP"]),
        "magstripe_fallback": int(entry[d] == ENTRY["magstripe"]),
        "atm_withdrawal": int(chan[d] == CHANNELS["ATM"]),
        "micro_amount": int(amt[d] < 2.0),
        "round_amount": int(abs((amt[d] % 50)) < 1.0 and amt[d] >= 50),
        "amount_gt_500": int(amt[d] > 500),
        "fenceable_mcc": int(mcc[d] in FENCEABLE),
        "gift_card_mcc": int(mcc[d] == MCC["giftcard"]),
        "crypto_mcc": int(mcc[d] == MCC["crypto"]),
        "foreign_country": int(country[d] != home),
        "night_local": int(hour[d] < 5),
        "is_declined": int(w["decline"][d] != DECLINE["none"]),
        "do_not_honor": int(w["decline"][d] == DECLINE["dnh"]),
        "cvv_failure": int(w["cvv"][d] == CVV["fail"]),
        "avs_mismatch": int(w["avs"][d] == AVS["fail"]),
        "three_ds_failed": int(w["tds"][d] == TDS["fail"]),
        "pin_verified": int(w["pin"][d] == 1),
        "short_burst": int(burst_ct >= 3),
        "rapid_fire": rapid,
        "new_country": int(country[d] not in set(hist_ct.tolist())) if len(hist_ct) else 0,
        "new_device": int(dev[d] not in set(hist_dev.tolist())) if len(hist_dev) else 0,
        "new_ip_subnet": int(ip[d] not in set(hist_ip.tolist())) if len(hist_ip) else 0,
        "velocity_spike": int((dt[-3:] < 0.15).sum() >= 3),
        "impossible_travel": imp,
        "unusual_country": int(country[d] not in known_countries),
        "on_holiday": int(w["on_trip"][d] == 1),
        "account_young": int(acct_young),
        "amount_z_extreme": int(z > 3.0),
    }
    return c


def generate(cfg: GenConfig) -> FraudData:
    N, T = cfg.n_sequences, cfg.seq_len
    K = len(CONCEPT_NAMES)
    numeric = {k: np.zeros((N, T)) for k in ("amount", "dt", "hour")}
    categorical = {k: np.zeros((N, T), dtype=int) for k in
                   ("channel", "entry", "mcc", "country", "device", "ip",
                    "cvv", "avs", "tds", "pin", "decline")}
    C = np.zeros((N, K), dtype=int)
    y = np.zeros(N, dtype=int)
    typ = np.array(["legit"] * N, dtype=object)
    attr = np.zeros((N, K), dtype=int)
    homes = np.zeros(N, dtype=int)

    typ_names = list(cfg.typ_mix)
    typ_p = np.array([cfg.typ_mix[t] for t in typ_names], float)
    typ_p /= typ_p.sum()

    for i in range(N):
        rng = key_rng(cfg.seed, "seq", i)
        arch = ARCHETYPES[rng.integers(len(ARCHETYPES))]
        home = int(rng.integers(N_COUNTRIES))
        homes[i] = home
        # each customer "knows" home + maybe one usual neighbor country
        known = {home}
        if rng.random() < 0.3:
            known.add((home + rng.integers(1, N_COUNTRIES)) % N_COUNTRIES)
        acct_young = int(rng.random() < 0.15)
        w = _legit_window(rng, T, home, arch)

        is_fraud = rng.random() < cfg.fraud_rate
        if not is_fraud:
            if rng.random() < cfg.legit_travel_rate:
                w = _apply_travel(rng, w, home)
            if rng.random() < cfg.legit_burst_rate:
                w = _apply_burst(rng, w)
            if rng.random() < cfg.legit_device_upgrade_rate:
                w = _apply_device_upgrade(rng, w)
            if rng.random() < cfg.legit_new_country_rate:
                w = _apply_new_country_trip(rng, w, home)
                known.add(int(w["country"][-1]))     # it becomes known (a real trip)
            if rng.random() < cfg.legit_night_rate:
                w = _apply_night(rng, w)
            if rng.random() < cfg.legit_nsf_rate:
                w = _apply_nsf(rng, w)
            if rng.random() < cfg.legit_micro_rate:
                w = _apply_legit_micro(rng, w)
            elif rng.random() < cfg.legit_bigticket_rate:
                w = _apply_legit_bigticket(rng, w)

        this_typ = None
        if is_fraud:
            this_typ = typ_names[rng.choice(len(typ_names), p=typ_p)]
            if this_typ in ("stolen_card_cnp", "account_takeover") and rng.random() < 0.4:
                w = _apply_travel(rng, w, home)      # fraud riding on a real trip (confounder)
            w = TYPOLOGY_FN[this_typ](rng, w, home)

        c = _concepts(w, home, known, acct_young)
        if this_typ is not None:
            y[i] = 1
            typ[i] = this_typ
            for dc in TYPOLOGY_DEFINING[this_typ]:
                attr[i, CONCEPT_NAMES.index(dc)] = 1

        for k in numeric:
            numeric[k][i] = w[k if k != "hour" else "hour"]
        numeric["amount"][i] = w["amount"]
        numeric["dt"][i] = w["dt"]
        numeric["hour"][i] = w["hour"]
        for k in categorical:
            categorical[k][i] = w[k]
        C[i] = [c[n] for n in CONCEPT_NAMES]

    return FraudData(numeric=numeric, categorical=categorical, concepts=C,
                     concept_names=CONCEPT_NAMES, y=y, typology=typ,
                     attribution_gt=attr, home_country=homes, cfg=cfg)
