"""Re-run of the v2 critique audit against a v3 export.

The original audit (see eval/ANALYSIS.md) found three disqualifying defects in
v2. This script recomputes exactly those quantities from the exported contract
directory, so the before/after comparison is reproducible:

    uv run python eval/audit_v3.py data/default_v3
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/default_v3")
ev = pd.read_parquet(out / "events.parquet")
truth = pd.read_parquet(out / "ground_truth" / "truth.parquet")
concepts = pd.read_parquet(out / "concepts.parquet")
gt = pd.read_parquet(out / "ground_truth" / "attribution_gt.parquet")
graph = json.loads((out / "concept_graph.json").read_text())

ev = ev.merge(truth[["event_id", "label_true", "typology"]], on="event_id")
y = ev["label_true"].to_numpy()
print(f"n={len(ev)}  fraud_rate={y.mean():.4f}")

# ---- 1. deterministic-leak check (v2: four features at P(fraud|x)=1.0) ------
print("\n--- raw feature P(fraud | value) — v2 had 1.000 on all four ---")
cb = graph["codebooks"]
for col, code, label in [("cvv", 2, "cvv=fail"), ("avs", 2, "avs=fail"),
                         ("tds", 3, "tds=fail"), ("entry", 2, "entry=magstripe")]:
    m = ev[col].to_numpy() == code
    legit_rate = m[y == 0].mean()
    prec = y[m].mean() if m.sum() else float("nan")
    print(f"{label:16s} legit occurrence={legit_rate:.4f}  P(fraud|value)={prec:.3f}")

# concept-level precision ceiling
cw = concepts.pivot(index="event_id", columns="concept", values="value")
cw = cw.loc[ev["event_id"]]
print("\n--- concept precision (v2: four concepts at 1.000; ceiling now 0.6) ---")
worst = []
for c in cw.columns:
    v = cw[c].to_numpy()
    if (v == 1).sum() >= 20:
        worst.append((float(y[v == 1].mean()), c))
for p, c in sorted(worst, reverse=True)[:6]:
    print(f"{c:20s} P(fraud|concept)={p:.3f}")

# ---- 2. attribution GT: template vs realized (v2 graded the raw template) ---
print("\n--- attribution GT: defines vs defines_realized vs cf_delta ---")
g = gt.groupby("concept")[["defines", "value", "defines_realized"]].sum()
tot_def = int(gt["defines"].sum())
tot_real = int(gt["defines_realized"].sum())
print(f"template defining cells: {tot_def}; realized (graded) cells: {tot_real} "
      f"({tot_real / tot_def:.2f} of template)")
fp_ids = truth.loc[truth["typology"] == "first_party", "event_id"]
fp_gt = gt[gt["event_id"].isin(fp_ids)]
print(f"first-party cf_delta all zero: {bool((fp_gt['cf_delta'] == 0).all())} "
      f"({fp_gt['event_id'].nunique()} events)")
inj_gt = gt[~gt["event_id"].isin(fp_ids)]
nz = (inj_gt.groupby("event_id")["cf_delta"].apply(lambda s: (s != 0).any())).mean()
print(f"injected fraud events with non-zero counterfactual delta: {nz:.2f}")

# ---- 3. first-party floor (v2: separable at AUC 0.80) -----------------------
val = json.loads((out / "validation.json").read_text())
print(f"\nfirst-party vs legit AUC (customer-disjoint): "
      f"{val['first_party_vs_legit_auc']:.3f}  (target ~0.5; v2 audit: 0.803)")
print(f"concepts in strict band: {val['n_in_band']}/{val['n_concepts']} "
      f"| leaks: {val['concept_leaks'] or 'none'}")
print(f"max single-feature tree AUC: {val['max_leakage_tree_auc']:.3f} "
      f"| max category precision: {val['max_category_precision']:.3f}")
