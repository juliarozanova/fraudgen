"""fraudgen CLI: generate a dataset, export the contract, write a validation report."""

from __future__ import annotations

import argparse
from pathlib import Path

from .export import export
from .generate import CONCEPT_LEVELS, GenConfig, generate
from .report import write_report
from .validate import validate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate a synthetic fraud dataset.")
    ap.add_argument("--out", default="data/default", help="output directory")
    ap.add_argument("--n", type=int, default=6000, help="number of sequences")
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraud-rate", type=float, default=0.18)
    ap.add_argument("--no-export", action="store_true", help="skip parquet export")
    args = ap.parse_args(argv)

    cfg = GenConfig(n_sequences=args.n, seq_len=args.seq_len, seed=args.seed,
                    fraud_rate=args.fraud_rate)
    print(f"[fraudgen] generating {args.n} sequences (seq_len={args.seq_len}, seed={args.seed}) ...")
    data = generate(cfg)
    out = Path(args.out)
    if not args.no_export:
        export(data, out)
        print(f"[fraudgen] exported contract to {out}")
    v = validate(data)
    write_report(v, CONCEPT_LEVELS, out, name=out.name)
    print(f"[fraudgen] fraud_rate={v['fraud_rate']:.3f}  max_leakage={v['max_leakage']:.3f}  "
          f"GBM AUC={v['baselines']['gbm_window']['auc']:.3f}")
    print(f"[fraudgen] report: {out/'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
