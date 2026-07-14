"""Export a generated dataset to the conceptlab data contract (parquet + json).

Layout (see ../plan.md §7.4 and conceptlab CONTRACT):

    out/
      events.parquet          # (seq_id, t, <columns>) — the model-input schema
      concepts.parquet        # (seq_id, concept, value, level) at decision point
      labels.parquet          # (seq_id, fraud, typology)
      ground_truth/
        attribution_gt.parquet  # (seq_id, concept, defines)
      concept_graph.json      # concept names, levels, typology defining sets

The events schema is a strict structural subset of everything exported — concept
columns are never in it, so they cannot leak into training inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .generate import (AVS, CHANNELS, CONCEPT_INPUT_DEPS, CONCEPT_LEVELS,
                       CONCEPT_NAMES, CVV, DECLINE, ENTRY, MCC, TDS,
                       TYPOLOGY_DEFINING, FraudData)


def _invert(d):
    return {str(v): k for k, v in d.items()}


CODEBOOKS = {
    "channel": _invert(CHANNELS), "entry": _invert(ENTRY), "mcc": _invert(MCC),
    "cvv": _invert(CVV), "avs": _invert(AVS), "tds": _invert(TDS),
    "decline": _invert(DECLINE), "pin": {"0": "no", "1": "yes"},
}

NUMERIC_COLS = ["amount", "dt", "hour"]
CATEGORICAL_COLS = ["channel", "entry", "mcc", "country", "device", "ip",
                    "cvv", "avs", "tds", "pin", "decline"]


def export(data: FraudData, out: str | Path) -> Path:
    out = Path(out)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    N, T = data.y.shape[0], data.cfg.seq_len

    # events (long form)
    rows = []
    seq = np.repeat(np.arange(N), T)
    t = np.tile(np.arange(T), N)
    ev = {"seq_id": seq, "t": t}
    for c in NUMERIC_COLS:
        ev[c] = data.numeric[c].reshape(-1)
    for c in CATEGORICAL_COLS:
        ev[c] = data.categorical[c].reshape(-1)
    ev["home_country"] = np.repeat(data.home_country, T)
    pd.DataFrame(ev).to_parquet(out / "events.parquet", index=False)

    # concepts at decision point
    K = len(CONCEPT_NAMES)
    cseq = np.repeat(np.arange(N), K)
    cname = np.tile(CONCEPT_NAMES, N)
    cval = data.concepts.reshape(-1)
    clevel = np.tile([CONCEPT_LEVELS[n] for n in CONCEPT_NAMES], N)
    pd.DataFrame({"seq_id": cseq, "concept": cname, "value": cval, "level": clevel}
                 ).to_parquet(out / "concepts.parquet", index=False)

    # labels
    pd.DataFrame({"seq_id": np.arange(N), "fraud": data.y,
                  "typology": data.typology.astype(str)}
                 ).to_parquet(out / "labels.parquet", index=False)

    # attribution ground truth
    pd.DataFrame({"seq_id": cseq, "concept": cname,
                  "defines": data.attribution_gt.reshape(-1)}
                 ).to_parquet(out / "ground_truth" / "attribution_gt.parquet", index=False)

    graph = {
        "concepts": [{"name": n, "level": CONCEPT_LEVELS[n]} for n in CONCEPT_NAMES],
        "typology_defining": TYPOLOGY_DEFINING,
        "concept_input_deps": {n: [list(d) for d in deps]
                               for n, deps in CONCEPT_INPUT_DEPS.items()},
        "codebooks": CODEBOOKS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "seq_len": T, "n_sequences": N,
    }
    (out / "concept_graph.json").write_text(json.dumps(graph, indent=2))
    return out
