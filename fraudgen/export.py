"""Export a generated dataset to the conceptlab data contract (v3).

Layout:

    out/
      events.parquet            # model-input schema ONLY (no labels, no latents)
      customers.parquet         # observable entity metadata (home country, signup)
      merchants.parquet         # observable merchant metadata
      concepts.parquet          # (event_id, concept, value, level) — every event
      labels.parquet            # event_id, label_reported, report_day (observable)
      ground_truth/
        truth.parquet           # label_true, typology, campaign_id, provenance,
                                # tier, latent flags (on_trip/session/sub/injected)
        attribution_gt.parquet  # fraud events x concepts: defines (template),
                                # value (realized), defines_realized, cf_value,
                                # cf_delta (paired counterfactual, campaign off)
        campaigns.parquet       # campaign plans (id, typology, victim, t0, params)
        customers_latent.parquet# known_countries, archetype (definition-of-record
                                # inputs for unusual_country etc.)
      concept_sets/manifests.json  # label-matched pos/neg example sets per concept
      concept_graph.json        # levels, defining sets, input deps, gradeable
                                # flags, codebooks, provenance/tier vocabularies

`events.parquet` is a strict structural subset: label columns, ground-truth
columns and latents never appear in it, so they cannot leak into model inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .generate import (CONCEPT_GRADEABLE, CONCEPT_INPUT_DEPS, CONCEPT_LEVELS,
                       CONCEPT_NAMES, PROVENANCE, TIER, TYPOLOGY_DEFINING,
                       Dataset)
from .world import AVS, CHANNELS, CVV, DECLINE, ENTRY, MCC, TDS


def _invert(d):
    return {str(v): k for k, v in d.items()}


CODEBOOKS = {
    "channel": _invert(CHANNELS), "entry": _invert(ENTRY), "mcc": _invert(MCC),
    "cvv": _invert(CVV), "avs": _invert(AVS), "tds": _invert(TDS),
    "decline": _invert(DECLINE), "pin": {"0": "no", "1": "yes"},
}

EVENT_COLS = ["event_id", "customer_id", "ts", "dt", "hour", "amount", "channel",
              "entry", "mcc", "country", "merchant", "device", "ip", "cvv",
              "avs", "tds", "pin", "decline"]
NUMERIC_COLS = ["ts", "dt", "hour", "amount"]
CATEGORICAL_COLS = ["channel", "entry", "mcc", "country", "merchant", "device",
                    "ip", "cvv", "avs", "tds", "pin", "decline"]


def export(d: Dataset, out: str | Path, manifests: dict | None = None) -> Path:
    out = Path(out)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    (out / "concept_sets").mkdir(exist_ok=True)
    ev = d.events

    ev[EVENT_COLS].to_parquet(out / "events.parquet", index=False)

    pd.DataFrame({
        "customer_id": [c.cid for c in d.world.customers],
        "home_country": [c.home for c in d.world.customers],
        "signup_day": [c.signup_day for c in d.world.customers],
    }).to_parquet(out / "customers.parquet", index=False)

    m = d.world.merchants
    pd.DataFrame({
        "merchant": np.arange(m.n), "mcc": m.mcc, "country": m.country,
        "online": m.online, "is_atm": m.is_atm, "birth_day": m.birth_day,
    }).to_parquet(out / "merchants.parquet", index=False)

    ev[["event_id", "label_reported", "report_day"]].to_parquet(
        out / "labels.parquet", index=False)

    ev[["event_id", "label_true", "typology", "campaign_id", "provenance",
        "tier", "on_trip", "session", "sub", "injected"]].to_parquet(
        out / "ground_truth" / "truth.parquet", index=False)

    # concepts: long form over every event
    n, K = len(ev), len(CONCEPT_NAMES)
    eid = ev["event_id"].to_numpy()
    pd.DataFrame({
        "event_id": np.repeat(eid, K),
        "concept": np.tile(CONCEPT_NAMES, n),
        "value": d.concepts.reshape(-1),
        "level": np.tile([CONCEPT_LEVELS[c] for c in CONCEPT_NAMES], n),
    }).to_parquet(out / "concepts.parquet", index=False)

    # attribution ground truth for fraud events: template + realized + paired
    # counterfactual (concept value with the campaign removed; first-party
    # events are untouched draws so cf == value and every delta is 0).
    fr = np.where(ev["label_true"].to_numpy() == 1)[0]
    typ = ev["typology"].to_numpy()
    def_mat = np.zeros((len(fr), K), dtype=np.int8)
    for r, i in enumerate(fr):
        for c in TYPOLOGY_DEFINING.get(typ[i], []):
            def_mat[r, CONCEPT_NAMES.index(c)] = 1
    val = d.concepts[fr]
    cfv = d.cf_concepts[fr]
    pd.DataFrame({
        "event_id": np.repeat(eid[fr], K),
        "concept": np.tile(CONCEPT_NAMES, len(fr)),
        "defines": def_mat.reshape(-1),
        "value": val.reshape(-1),
        "defines_realized": (def_mat & val).reshape(-1),
        "cf_value": cfv.reshape(-1),
        "cf_delta": (val.astype(np.int16) - cfv.astype(np.int16)).reshape(-1),
    }).to_parquet(out / "ground_truth" / "attribution_gt.parquet", index=False)

    pd.DataFrame({
        "campaign_id": [c.id for c in d.campaigns],
        "typology": [c.typology for c in d.campaigns],
        "customer_id": [c.cid for c in d.campaigns],
        "t0": [c.t0 for c in d.campaigns],
        "params": [json.dumps(c.params) for c in d.campaigns],
    }).to_parquet(out / "ground_truth" / "campaigns.parquet", index=False)

    pd.DataFrame({
        "customer_id": [c.cid for c in d.world.customers],
        "archetype": [c.archetype for c in d.world.customers],
        "known_countries": [json.dumps(list(c.known_countries))
                            for c in d.world.customers],
    }).to_parquet(out / "ground_truth" / "customers_latent.parquet", index=False)

    if manifests is not None:
        (out / "concept_sets" / "manifests.json").write_text(
            json.dumps(manifests, indent=1))

    graph = {
        "concepts": [{"name": c, "level": CONCEPT_LEVELS[c],
                      "gradeable": CONCEPT_GRADEABLE[c]} for c in CONCEPT_NAMES],
        "typology_defining": TYPOLOGY_DEFINING,
        "provenance": PROVENANCE, "tier": TIER,
        "concept_input_deps": {c: [list(x) for x in deps]
                               for c, deps in CONCEPT_INPUT_DEPS.items()},
        "codebooks": CODEBOOKS,
        "event_cols": EVENT_COLS, "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "units": {"ts": "days from window start", "dt": "hours since previous "
                  "event (first event capped at 168)", "hour": "local clock "
                  "hour derived from ts"},
        "n_events": int(n), "n_customers": d.cfg.n_customers,
        "cutoff_day": d.cfg.cutoff_day,
        "novel_typologies": list(d.cfg.novel_typologies),
    }
    (out / "concept_graph.json").write_text(json.dumps(graph, indent=2))
    return out
