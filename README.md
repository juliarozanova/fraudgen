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

## What's in v2

**28 concepts** across three levels (L0 row-identity, L1 behavioral/window, L2
entity/latent), including the **verification signals** that are the strongest
real-world fraud features — CVV, address verification, 3-D Secure, PIN, decline
reason codes. Every concept is generated inside a **target correlation band**
(`CORR_BANDS` in `generate.py`) with a legitimate "innocent twin" pathway; the
validation report shows spec-vs-realized (28/28 in band on the default config).

**Seven typologies:** `card_testing`, `enumeration_attack` (BIN attack),
`stolen_card_cnp`, `account_takeover`, `counterfeit_pos`, `lost_stolen_pos`,
`first_party` (the Bayes floor). Each carries a defining concept set = the
per-event attribution ground truth.

Counter-based replayable RNG underpins the `resimulate()` counterfactual API.

See `plan.md` and conceptlab's `plan_domain_concepts.md` for the full ~86-concept
taxonomy and the parts deferred past this phase-1 slice (continuous timelines at
50M-event scale, high-cardinality merchant embeddings / CPP cohorts, chargeback-
delay label maturity, and the remaining typologies).
