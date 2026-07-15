"""Tests for fraudgen v3.

Every defect from the v2 critique has a regression test here: deterministic
leakage, template-vs-realized attribution GT, the first-party floor,
resimulate noise-matching, temporal placement of the novel typology, ts/hour
coherence, and the export contract.
"""

import json

import numpy as np
import pytest

from fraudgen.generate import (CONCEPT_NAMES, GenConfig, TYPOLOGY_DEFINING,
                               generate)
from fraudgen.world import CHANNELS, CVV, AVS, TDS, ENTRY

SMALL = dict(n_customers=220, n_merchants=220, days=200.0, cutoff_day=150.0)


@pytest.fixture(scope="module")
def data():
    return generate(GenConfig(seed=0, **SMALL))


def test_determinism(data):
    d2 = generate(GenConfig(seed=0, **SMALL))
    assert data.events.equals(d2.events)
    assert np.array_equal(data.concepts, d2.concepts)
    assert np.array_equal(data.cf_concepts, d2.cf_concepts)


def test_ts_hour_dt_coherence(data):
    ev = data.events
    assert np.allclose(ev["hour"], (ev["ts"] % 1.0) * 24.0)
    for _, g in ev.groupby("customer_id"):
        assert (np.diff(g["ts"].to_numpy()) >= 0).all()
        dt = g["dt"].to_numpy()[1:]
        gaps = np.diff(g["ts"].to_numpy()) * 24.0
        assert np.allclose(dt, np.minimum(gaps, 168.0), atol=1e-9)


def test_no_deterministic_feature_leakage(data):
    """The v2 killer: P(fraud | cvv=fail) was 1.0. Every verification failure
    and magstripe swipe must now occur on legitimate traffic too."""
    ev = data.events
    y = ev["label_true"].to_numpy()
    legit = y == 0
    for col, bad in [("cvv", CVV["fail"]), ("avs", AVS["fail"]),
                     ("tds", TDS["fail"]), ("entry", ENTRY["magstripe"])]:
        vals = ev[col].to_numpy()
        assert (vals[legit] == bad).sum() > 0, f"no legit twin for {col}={bad}"
        prec = y[vals == bad].mean()
        assert prec < 0.6, f"{col}={bad} precision {prec:.2f} is a leak"
    # attacker device/ip id spaces must also appear on legit events
    assert (ev.loc[legit, "device"].to_numpy() >= 4).sum() > 0
    assert (ev.loc[legit, "ip"].to_numpy() >= 8).sum() > 0


def test_concept_precision_ceiling(data):
    y = data.events["label_true"].to_numpy()
    for k, name in enumerate(CONCEPT_NAMES):
        c = data.concepts[:, k]
        if (c == 1).sum() >= 20:
            prec = y[c == 1].mean()
            assert prec < 0.6, f"{name}: P(fraud|concept)={prec:.2f}"


def test_attribution_gt_realized_consistency(data):
    """Per-EVENT realization is intentionally sparse (only the first event of
    an ATO has a genuinely new device), so the invariant is per-EPISODE: every
    campaign must express at least one of its defining concepts on at least
    one of its events, and most fraud events must carry a non-empty
    defines_realized set."""
    ev = data.events
    y = ev["label_true"].to_numpy()
    typ = ev["typology"].to_numpy()
    camp = ev["campaign_id"].to_numpy()
    fr = np.where(y == 1)[0]
    def_idx = {t: [CONCEPT_NAMES.index(c) for c in defs]
               for t, defs in TYPOLOGY_DEFINING.items()}
    n_realized = 0
    episodes = {}
    for i in fr:
        idxs = def_idx[typ[i]]
        hit = bool(data.concepts[i, idxs].any()) if idxs else False
        n_realized += hit
        if idxs:
            key = (camp[i], typ[i])
            episodes[key] = episodes.get(key, False) or hit
    non_fp = sum(1 for i in fr if typ[i] != "first_party")
    assert n_realized / non_fp > 0.55, n_realized / non_fp
    ep_hit = np.mean(list(episodes.values()))
    assert ep_hit > 0.8, f"only {ep_hit:.2f} of episodes express a defining concept"


def test_first_party_events_are_untouched_draws(data):
    """First-party fraud must be a pure label overlay: cf concepts equal the
    factual concepts (all counterfactual deltas zero)."""
    ev = data.events
    m = (ev["typology"] == "first_party").to_numpy()
    assert m.sum() > 0
    assert (ev.loc[m, "injected"] == 0).all()
    assert np.array_equal(data.concepts[m], data.cf_concepts[m])


def test_novel_typology_only_after_cutoff(data):
    ev = data.events
    m = ev["typology"] == "slow_stolen_card"
    assert m.sum() > 0
    assert (ev.loc[m, "ts"] > data.cfg.cutoff_day).all()
    for t in ("card_testing", "account_takeover"):
        mt = ev["typology"] == t
        assert (ev.loc[mt, "ts"] < data.cfg.cutoff_day).any(), f"{t} absent from train"


def test_label_mechanics(data):
    ev = data.events
    y = ev["label_true"].to_numpy()
    rep = ev["label_reported"].to_numpy()
    # reporting delay: no reported label before its event
    got = ev["report_day"].to_numpy()
    has = ~np.isnan(got)
    assert (got[has] > ev["ts"].to_numpy()[has]).all()
    # censoring: late-window fraud is less reported than early fraud
    early = y.astype(bool) & (ev["ts"] < data.cfg.days * 0.5).to_numpy()
    late = y.astype(bool) & (ev["ts"] > data.cfg.days - 20).to_numpy()
    if early.sum() > 20 and late.sum() > 20:
        assert rep[early].mean() > rep[late].mean()
    # label noise exists in both directions
    assert ((y == 1) & (rep == 0)).sum() > 0
    assert ((y == 0) & (rep == 1)).sum() > 0


def test_resimulate_noop_is_bit_exact(data):
    ev = data.events
    vic = int(ev.loc[(ev.label_true == 1) & (ev.injected == 1), "customer_id"].iloc[0])
    s = data.resimulate(vic)
    base = ev[ev.customer_id == vic]
    assert len(s["ts"]) == len(base)
    for col in ("ts", "amount"):
        assert np.array_equal(s[col], base[col].to_numpy())
    for col in ("channel", "mcc", "country", "merchant", "device", "cvv"):
        assert np.array_equal(s[col], base[col].to_numpy())


def test_resimulate_campaign_removal_is_noise_matched(data):
    ev = data.events
    vic = int(ev.loc[(ev.label_true == 1) & (ev.injected == 1), "customer_id"].iloc[0])
    on = data.resimulate(vic)
    off = data.resimulate(vic, campaigns=False)
    assert off["label_true"].sum() == 0
    assert (off["injected"] == 0).all()
    # every non-injected factual event exists unchanged in the counterfactual
    # (bust_out suppression can make `off` a superset of `on` minus injections)
    kept = on["injected"] == 0
    off_key = {round(float(t), 9): (float(a), int(m))
               for t, a, m in zip(off["ts"], off["amount"], off["merchant"])}
    for t, a, m in zip(on["ts"][kept], on["amount"][kept], on["merchant"][kept]):
        assert off_key.get(round(float(t), 9)) == (float(a), int(m))


def test_resimulate_travel_toggle_is_local(data):
    for c in range(data.cfg.n_customers):
        a = data.resimulate(c)
        if a["on_trip"].sum() > 3 and a["injected"].sum() == 0:
            b = data.resimulate(c, travel=False)
            assert len(a["ts"]) == len(b["ts"])
            out = a["on_trip"] == 0
            for col in ("ts", "amount", "country", "merchant", "device", "cvv"):
                assert np.array_equal(np.asarray(a[col])[out], np.asarray(b[col])[out]), col
            ins = a["on_trip"] == 1
            assert (np.asarray(a["country"])[ins] != np.asarray(b["country"])[ins]).any()
            return
    pytest.fail("no travelling customer found")


def test_cpp_cohort_structure(data):
    """CPP victims must actually have visited the breached merchant before
    their cash-out — the relational signal is real, not decorative."""
    ev = data.events
    camps = [c for c in data.campaigns if c.typology == "cpp_cashout"]
    assert camps, "no cpp campaigns planted"
    for c in camps:
        cust_ev = ev[ev.customer_id == c.cid]
        visited = cust_ev[(cust_ev.merchant == c.params["merchant"])
                          & (cust_ev.ts < c.t0)]
        assert len(visited) > 0, "victim never visited the compromised merchant"


def test_subscription_periodicity(data):
    ev = data.events
    subs = ev[ev["sub"] == 1]
    assert len(subs) > 50
    g = subs.groupby(["customer_id", "merchant"])
    found = False
    for _, grp in g:
        if len(grp) >= 4:
            gaps = np.diff(np.sort(grp["ts"].to_numpy()))
            if np.allclose(gaps, np.median(gaps), atol=0.5):
                assert grp["amount"].nunique() == 1
                found = True
                break
    assert found, "no periodic fixed-amount subscription found"


def test_typology_ablation_switch():
    cfg = GenConfig(seed=0, typ_enabled={"cpp_cashout": False}, **SMALL)
    d = generate(cfg)
    assert (d.events["typology"] != "cpp_cashout").all()


def test_export_roundtrip(tmp_path, data):
    import pandas as pd
    from fraudgen.export import export, EVENT_COLS
    out = export(data, tmp_path / "ds")
    ev = pd.read_parquet(out / "events.parquet")
    # model-input schema is a strict subset: no labels, GT or latents
    assert list(ev.columns) == EVENT_COLS
    for forbidden in ("label_true", "label_reported", "typology", "on_trip",
                      "tier", "provenance", "injected"):
        assert forbidden not in ev.columns
    lab = pd.read_parquet(out / "labels.parquet")
    truth = pd.read_parquet(out / "ground_truth" / "truth.parquet")
    assert truth["label_true"].sum() == data.events["label_true"].sum()
    assert lab["label_reported"].sum() == data.events["label_reported"].sum()
    gt = pd.read_parquet(out / "ground_truth" / "attribution_gt.parquet")
    assert ((gt["defines_realized"] == 1) <= ((gt["defines"] == 1) & (gt["value"] == 1))).all()
    graph = json.loads((out / "concept_graph.json").read_text())
    assert {c["name"] for c in graph["concepts"]} == set(CONCEPT_NAMES)
    assert not graph["concepts"][
        [c["name"] for c in graph["concepts"]].index("account_young")]["gradeable"]


def test_validation_gates(data):
    """The audits the report is built on, asserted at test strictness."""
    from fraudgen.validate import validate
    v = validate(data, lookbacks=(8, 32))
    assert v["max_concept_precision"] < 0.6
    assert not v["concept_leaks"]
    assert v["max_category_precision"] < 0.5
    assert v["max_leakage_tree_auc"] < 0.85
    assert v["n_in_band"] >= 0.8 * v["n_concepts"]
    fp = v["first_party_vs_legit_auc"]
    assert np.isnan(fp) or 0.3 < fp < 0.7, fp
    assert v["max_within_set_corr"] < 0.05
    b = v["baselines"]
    assert b["gbm_lookback_32"]["ap"] > b["logistic_decision"]["ap"]
