# fraudgen

A **synthetic transaction fraud dataset generator** — a controlled testbed for
(1) transaction-model architectures and (2) concept-based explainability of fraud
decisions.

Fraud is planted, not sprinkled: each window of a customer's transactions may be
hijacked by a labeled **typology** (card-testing bursts, foreign cash-out,
account takeover, behaviorally-normal first-party fraud), and every fraud event
carries the **defining concept set** that explains *why* it is fraud. Legitimate
look-alikes (real shopping bursts, travel episodes) are planted at quotas so that
concepts are **decorrelated** from the label — without which every concept
detector is secretly a fraud detector.

## Why it exists

- **For architectures.** A realistic-enough, fully-labeled stream with a
  known Bayes floor (first-party fraud is undetectable by construction), a
  history-informative signal (a window-aggregate GBM beats a decision-only
  logistic model — a sequence model should beat the GBM), and no single-feature
  leakage. The "must-beat" reference for a causal TabBERT / transformer.
- **For interpretability.** It exports the [conceptlab](https://github.com/juliarozanova/conceptlab)
  **data contract**, so concept-attribution methods validated on conceptlab's
  exact-ground-truth configs run unchanged here, graded against the
  typology-defining concepts. The bridge that justifies trusting fraud
  explanations on real data.

## Quickstart

```bash
uv sync
uv run fraudgen --out data/default --n 6000            # generate + export + validation report
open data/default/report.html
```

This writes the contract (`events.parquet`, `concepts.parquet`, `labels.parquet`,
`ground_truth/attribution_gt.parquet`, `concept_graph.json`) plus a validation
report. To run concept attribution on it, point conceptlab's fraud bridge at the
export directory.

## Live reports

- **[Dataset validation report](https://juliarozanova.github.io/fraudgen/report.html)** — fraud
  rate, typology mix, the decorrelation audit, the Bayes floor, baseline separation.
- **[Concept-attribution transfer report](https://juliarozanova.github.io/conceptlab/fraud_runs/fraud_default/report.html)**
  (rendered by conceptlab) — per-typology attribution hit-rate and the "global attribution is
  ill-posed for heterogeneous fraud" finding.

## What's in v1

Typologies: `card_testing`, `foreign_cashout`, `account_takeover`, `first_party`.
Concepts across three levels (row identity → behavioral/window → typology), with
`resimulate()` counterfactual support built on counter-based replayable RNG.

See `plan.md` for the full design, including the parts deferred past v1 (per-customer
point processes at scale, merchant embeddings / CPP cohorts, chargeback-delay label
maturity, and the remaining typologies).
