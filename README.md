# fraudgen

A **synthetic transaction fraud dataset generator** — a controlled testbed for
(1) transaction-model architectures over tabular time series and (2)
concept-based explainability of fraud decisions.

v3 generates **continuous per-customer event streams** over a configurable
timeline (default 360 days, ~1,200 customers, ~300k events) from a latent world
of Zipf-popularity merchants, habit sets, subscriptions, travel episodes,
shopping sessions and device upgrades. Fraud is planted by **campaign agents**
applied as *removable overlays* on the legit streams — ten labeled typologies,
each carrying per-event attribution ground truth.

## Design commitments (and how they are enforced)

- **No deterministic giveaways.** Every strong signal has a legitimate twin
  pathway: CVV typos, AVS mismatches after a move, 3-DS friction failures,
  magstripe-fallback terminals, border-town hops, guest checkouts, hotel wifi,
  genuine device upgrades drawn from the same id space attackers use. The
  validation suite enforces a **precision ceiling** (no concept with
  P(fraud | concept) above 0.6) and a per-feature shallow-tree AUC audit on a
  temporal split — not just correlation bands, which low prevalence can hide
  behind.
- **Real time, real splits.** Events carry timestamps; `hour` is derived from
  `ts` and `dt` is hours since the previous event, so clock time and
  inter-arrival structure are coherent. Validation always uses a **temporal
  split** (default day 270 of 360). Labels have **chargeback delay**
  (Gamma-distributed), end-of-window censoring, unreported fraud and erroneous
  chargebacks: `label_reported` + `report_day` is what a model may train on,
  `label_true` is for evaluation, and the report quantifies the gap.
- **The Bayes floor is checked, not asserted.** First-party fraud relabels a
  random subset of the customer's *own unmodified purchases*; a
  customer-disjoint discriminator between first-party and legit events must
  score near AUC 0.5 and the realized value is printed in the report.
- **Attribution GT is event-level.** `attribution_gt.parquet` exports the
  typology template (`defines`), the realized concept values (`value`), their
  intersection (`defines_realized` — what methods should be graded against),
  and a **paired counterfactual** (`cf_value`, `cf_delta`): the concept value
  recomputed against the campaign-free resimulated stream. First-party events
  have all-zero deltas by construction.
- **Counterfactuals are real.** Every random draw is keyed per
  `(seed, customer, process)` with positionally consumed arrays, so
  `Dataset.resimulate(cid, travel=False | device_upgrade=False | campaigns=False)`
  is noise-matched: a no-op toggle reproduces the stream bit-for-bit, and
  toggling travel changes country/merchant/amount *only inside the episodes*.
  This is tested.

## Concepts and typologies

**30 concepts** on three levels (L0 row, L1 trailing-window/history, L2
entity/latent), each with a strict target correlation band, a documented
definition of record, declared input-cell dependencies, and a `gradeable` flag
(`account_young`, `on_holiday`, `unusual_country` need entity metadata or
latents that a pure input-attribution method cannot see — they are excluded
from input-level grading and the metadata is exported for everything else).

**Ten typologies:** `card_testing`, `enumeration_attack`, `stolen_card_cnp`,
`account_takeover` (long-baseline device/geo contradiction), `counterfeit_pos`
(impossible travel), `lost_stolen_pos` (night ATM runs), `cpp_cashout`
(common-point-of-compromise cohorts — the relational merchant signal),
`bust_out` (nurture-then-ramp), `first_party` (the Bayes floor) and
`slow_stolen_card` — a **novel typology planted only after the train/test
cutoff** with an inverted signature, so memorizing known patterns measurably
fails. Each event carries a `provenance` tag (velocity / long_baseline /
relational_cpp / ramp_trajectory / geo_velocity / point_anomaly /
novel_pattern / none) and a difficulty `tier` (0/1/2/3/X), enabling the
technique × planted-signal matrix in the report. Typologies can be disabled
individually (`--disable cpp_cashout`, or `GenConfig.typ_enabled`) for
ablation pairs, and the innocent-twin rates are config knobs (set them to 0 to
reproduce the classic leakage failure on purpose).

## Quickstart

```bash
uv sync
uv run fraudgen --out data/default            # generate + export + validate + report
uv run fraudgen --out data/tf --transformer   # + causal-transformer baseline (needs torch)
open data/default/report.html
```

Exports follow the conceptlab contract: `events.parquet` (model inputs only —
a strict structural subset), `customers.parquet` / `merchants.parquet`
(observable entity metadata), `concepts.parquet`, `labels.parquet`
(reported labels + report day), `concept_sets/manifests.json` (label-matched
pos/neg example sets per concept) and `ground_truth/` (`truth.parquet`,
`attribution_gt.parquet`, `campaigns.parquet`, `customers_latent.parquet`)
plus `concept_graph.json` and `validation.json`.

## Baselines shipped

Logistic regression on the decision event; gradient-boosted trees on trailing
windows with a **lookback ablation** (8 vs 64 events) that isolates the
long-baseline typologies; an optional ~150k-parameter **causal transformer**
(`--transformer`, torch) evaluated with the same metrics; a per-concept
decodability probe. All trained on reported labels over the temporal split and
scored on true labels (AUC, AP, recall @ 0.5% FPR, per-typology and
per-provenance recall @ 1% alert budget).

## Known limitations (deliberate, documented)

- Scale: a few hundred thousand events per run (pure-Python inner loops); the
  1B-event regime, merchant name grammars, and multi-currency realism from
  `plan.md` are out of scope for this slice.
- Merchant-side fraud (bust-out *merchants*), P2P mule chains, and adversarial
  fraud that adapts to a deployed model are not modeled; fresh/tail-merchant
  cash-out bias and CPP cohorts carry the merchant-signal load instead.
- Difficulty tiers are rule-derived from concepts (tier 0/1) and typology
  (2/3/X), not from a learned oracle.

See `plan.md` for the original full design document.
