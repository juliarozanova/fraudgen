"""fraudgen CLI: generate a dataset, export the contract, write a validation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export import export
from .generate import CONCEPT_LEVELS, GenConfig, generate
from .report import write_report
from .validate import validate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate a synthetic fraud dataset (v3).")
    ap.add_argument("--out", default="data/default", help="output directory")
    ap.add_argument("--customers", type=int, default=1200)
    ap.add_argument("--merchants", type=int, default=400)
    ap.add_argument("--days", type=float, default=360.0)
    ap.add_argument("--cutoff-day", type=float, default=270.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraud-rate", type=float, default=0.006,
                    help="event-level true-fraud rate")
    ap.add_argument("--no-export", action="store_true", help="skip parquet export")
    ap.add_argument("--transformer", action="store_true",
                    help="also train the causal-transformer baseline (needs torch)")
    ap.add_argument("--disable", action="append", default=[],
                    help="ablation: disable a typology (repeatable)")
    args = ap.parse_args(argv)

    cfg = GenConfig(n_customers=args.customers, n_merchants=args.merchants,
                    days=args.days, cutoff_day=args.cutoff_day, seed=args.seed,
                    fraud_event_rate=args.fraud_rate,
                    typ_enabled={t: False for t in args.disable})
    print(f"[fraudgen] generating streams for {args.customers} customers over "
          f"{args.days:.0f} days (seed={args.seed}) ...")
    data = generate(cfg)
    ev = data.events
    print(f"[fraudgen] {len(ev)} events, true fraud rate "
          f"{ev['label_true'].mean():.4f}, reported {ev['label_reported'].mean():.4f}")
    print("[fraudgen] validating (temporal split, baselines, audits) ...")
    v = validate(data, with_transformer=args.transformer)
    out = Path(args.out)
    if not args.no_export:
        export(data, out, manifests=v.get("manifests"))
        print(f"[fraudgen] exported contract to {out}")
    write_report(v, CONCEPT_LEVELS, out, name=out.name)
    (out / "validation.json").write_text(json.dumps(
        {k: val for k, val in v.items() if k != "manifests"}, indent=1, default=float))
    print(f"[fraudgen] concepts in band {v['n_in_band']}/{v['n_concepts']} · "
          f"max concept precision {v['max_concept_precision']:.2f} · "
          f"max tree AUC {v['max_leakage_tree_auc']:.3f} · "
          f"first-party AUC {v['first_party_vs_legit_auc']:.3f}")
    for name, b in v["baselines"].items():
        print(f"[fraudgen]   {name:24s} AUC {b['auc']:.3f}  AP {b['ap']:.3f}  "
              f"R@0.5%FPR {b['recall_at_0.5pct_fpr']:.3f}")
    print(f"[fraudgen] report: {out / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
