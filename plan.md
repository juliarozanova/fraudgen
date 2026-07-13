# Synthetic Transaction Fraud Dataset Generator — Implementation Plan

## Context and Purpose

This module generates a **synthetic tabular time-series dataset of card transactions with fraud labels**, to serve as the experimental testbed for a transaction foundation model (causal TabBERT-variant and its competitors). The modelling questions it must be able to discriminate between are the ones from the architecture discussion: event-token fusion and numeric encodings (PLE/Fourier), Δt-aware attention, history amortization (KV-cache transformer vs. SSM/linear-attention recurrent state vs. snapshot two-tier), InfoNCE merchant embeddings with logQ correction and hashed tail embeddings, MoR/early-exit/cascade adaptive compute, Muon, NLL-as-anomaly-score, imbalance handling, auxiliary heads, and label-maturity-aware temporal evaluation.

**Second purpose (added):** the dataset is also the transfer target for the **concept-based explainability testbed** in the conceptlab repo (branch `tabular-concepts`, see its `plan_tabular_concepts.md` and `CONTRACT.md`). Fraud decisions of the trained model will be explained with respect to input values and to labeled intermediate concepts (low-level: "card not present", "amount>500"; high-level: "short burst of transactions", "on holiday", "unusual country transaction"; and typologies themselves). §8 specifies the concept layer, its exports, and the generator requirements it adds. Methods validated on conceptlab's exact-ground-truth configs are then run here, where ground truth is still known — the bridge that justifies trusting the same explanations on real data.

**The design principle that follows:** it is not enough for the data to look realistic. Each modelling technique must have a corresponding **planted signal** in the generative process — a fraud pattern or data structure that is *only* (or much more easily) exploitable by that technique — and every planted signal must be **tagged in exported ground truth** so evaluations can attribute performance differences to specific capabilities, not noise. A benchmark that all methods ace, or all fail equally, is useless.

A secondary requirement is realism of the *nuisance structure* (Zipfian merchants, bursty event streams, seasonality, label delay and noise): the throughput/latency techniques under test (sequence packing, per-customer state, cascades) only differentiate themselves when the data has realistic scale, skew, and sequence-length distributions.

**Deliverable:** a Python package `fraudgen/` in this repo, config-driven, deterministic under seed, emitting partitioned Parquet plus ground-truth sidecar files, with a validation suite proving the planted signals exist and are learnable.

---

## 1. World Model (the legitimate economy)

Generation is a two-layer process: a **latent world** of entities with persistent behavioral state, and an **event process** that emits transactions from that world. Fraud is injected afterwards as campaigns that hijack entities (§2).

### 1.1 Entities

- **Customers** (~100K default, configurable to 10M+): each drawn from a mixture of **behavioral archetypes** (e.g., urban commuter, online-heavy, family shopper, frequent traveler, cash-adjacent light user, student). An archetype defines: MCC preference distribution, amount distribution parameters per MCC, transaction intensity, home geo, travel propensity, subscription count, payday cycle (weekly/biweekly/monthly + jitter), channel mix (POS/CNP/contactless), and active device set. Archetype parameters are per-customer jittered so no two customers are identical.
- **Cards**: 1–3 per customer; card attributes (credit/debit, network); cards can be reissued (id changes, behavior persists) — a mild realistic annoyance for entity resolution.
- **Merchants** (~1M default): popularity follows **Zipf** (exponent ~1.0, configurable — this is what makes logQ correction matter). Attributes: MCC, geo, ticket-size distribution (lognormal, MCC-dependent), online/offline mix, generated **name string** (so char-n-gram feature towers have something to chew on: names correlate with MCC/geo/chain via a template grammar), chain vs. independent. **Merchant lifecycle**: births and deaths throughout the dataset window (~2–5%/month turnover), with new merchants ramping volume — essential because "fresh merchants are where the fraud is" must be true here too.
- **Devices / IPs**: per-customer device set for CNP transactions; device sharing within households; IP geo usually consistent with home geo.

### 1.2 Event process

- Per-customer **marked temporal point process**: non-homogeneous Poisson baseline with diurnal × day-of-week × payday intensity modulation, plus **Hawkes self-excitation** to produce shopping sessions (a purchase raises short-term intensity — bursty inter-arrival times, heavy-tailed Δt distribution). This is what makes Δt encodings and time-decay attention non-trivial.
- **Merchant choice**: mixture of (a) **habit set** — each customer has recurring merchants (weekly grocery, daily coffee) revisited with high probability, (b) popularity-weighted exploration within preferred MCCs, geo-gated, (c) **subscriptions** — fixed-amount, fixed-period events (these make next-event prediction and multi-token prediction meaningfully learnable, and give the NLL anomaly score a low-entropy baseline to deviate from).
- **Amounts**: MCC- and merchant-conditioned lognormal, with realistic point masses (x.99, x.00, round tens), occasional tips/multipliers. Season and inflation drift (~3%/yr) applied globally.
- **Geo**: transactions near home geo; travel episodes (archetype-dependent) shift geo coherently for days at a time — crucial so that geo-mismatch is *not* a trivial fraud giveaway (legit travel is the confounder).
- **Declines**: a simple issuer rule layer declines some legit transactions (insufficient funds, expired card) so `is_declined` exists as an auxiliary target and declines aren't synonymous with fraud.
- **Non-stationarity**: customer base grows over the window; archetype mix drifts; holiday effects (configurable calendar: Black Friday, December ramp).

Default window: **18 months** (needs to be long enough for long-history signals and label maturity dynamics). Default volume: ~10M events; must scale to 1B+ (§5).

## 2. Fraud Campaign Layer

Fraud is generated by **campaign agents** overlaid on the legit world. Each campaign has an operator with resources, a typology, tactic parameters, a start/end time, and (for some typologies) **tactic drift** across waves. Campaigns hijack existing entities (cards, accounts, merchants) rather than creating disjoint fake traffic — fraudulent events interleave with the victim's ongoing legit stream.

Target overall fraud rate: **~0.2% of events** (configurable 0.05%–1%), unevenly distributed across segments (CNP >> POS, some MCCs and geos hotter) so prior correction and calibration are genuinely tested.

### Typologies (v1)

Each typology below states its mechanism and — critically — **which modelling capability it is planted to reward**.

1. **Stolen-card CNP with card testing** — operator acquires a batch of card numbers; per card: rapid micro-authorizations ($0.50–$2) at a small set of card-testing-friendly merchants within minutes (many declined), then hours later cash-out at fenceable-goods MCCs (electronics, gift cards, gambling) at 5–20× the customer's typical ticket, geo-inconsistent.
   *Rewards*: Δt/velocity modelling (the burst), short-range sequential context, decline-pattern auxiliary signal.

2. **Account takeover (ATO)** — new device + new IP geo appears on an account, followed by a small probe purchase, then escalating drains. The fraudulent transactions individually resemble plausible purchases; the tell is **deviation from the customer's long-term behavioral baseline** (device history, home geo distribution, MCC habits accumulated over months).
   *Rewards*: **long-context / recurrent-state architectures**. Parameterize the "baseline lookback needed" (how far back the contradicting evidence lives — 50, 200, 500 events) so KV-window truncation vs. SSM state can be separated experimentally.

3. **Common-point-of-compromise (skimming/breach)** — a compromised merchant leaks all cards that transacted there during a breach window; weeks later those cards see counterfeit POS/CNP activity. The individual fraud events look like typology-1 cash-outs, but the *cohort structure* (all victims share an earlier merchant) is the distinguishing signal.
   *Rewards*: **merchant embeddings** — a model with good merchant representations can learn "cards that visited merchant M are hot" during fine-tuning; per-customer sequence models without merchant identity can't. This is the strongest planted signal for InfoNCE embedding quality.

4. **Fraudulent merchants (bust-out and collusion)** — (a) *bust-out merchant*: a fresh merchant builds plausible volume for weeks then spikes with stolen-card traffic and dies; (b) *collusion*: existing tail merchant runs stolen cards mixed into normal traffic. Fraud is concentrated in **fresh and tail merchants**, whose IDs have little or no training history but whose metadata (MCC, name n-grams, geo, ticket stats, age) is informative.
   *Rewards*: **hashed/compositional tail embeddings + merchant feature tower + merchant-ID dropout**. Critically, at test time these are *new* merchant IDs — memorizing known-bad IDs must fail.

5. **Synthetic identity / bust-out customer** — an account behaves modestly and normally for a long **nurture period** (3–9 months, low volume, on-time patterns), then rapidly maxes out and vanishes. During nurture it is indistinguishable from a light user; the ramp is the signal, and its interpretation depends on total account history length and shape.
   *Rewards*: long-history amortization again, but at a different timescale than ATO (account-lifetime trajectory vs. recent-baseline contradiction).

6. **First-party ("friendly") fraud** — a segment of customers charge back genuinely normal purchases. Transactions are drawn from the customer's *own* legit distribution: **behaviorally (nearly) undetectable at transaction time** by construction, with only weak priors (segment demographics, digital-goods MCC skew).
   *Rewards*: nothing — and that's the point. It sets a known **irreducible Bayes floor**, punishes overconfident models, and tests calibration. Export it tagged so evals can report performance with/without it.

7. **Novel typology, test-window only** — one held-out typology (e.g., subscription-abuse or refund fraud, or simply a parameter regime of typology 1 with inverted signatures) that appears **only after the train/validation cutoff**.
   *Rewards*: the **pretrained-NLL anomaly score** and generalization; punishes pure supervised memorization of known patterns.

### Difficulty stratification (for adaptive compute)

Every event gets a ground-truth **difficulty tier**:
- **Tier 0 (~85–90%)**: trivially legit — habitual merchant, typical amount, home geo (a logistic regression on 5 features should clear these).
- **Tier 1**: legit but anomalous-looking (travel, gifts, first visit to a big merchant) — the false-positive bait.
- **Tier 2**: fraud detectable from recent context (bursts, geo+amount combos).
- **Tier 3**: fraud detectable only via long history or relational structure (ATO tail, CPP, nurture bust-out).
- **Tier X**: first-party fraud (undetectable).

This distribution is what makes **MoR / early-exit / cascade** experiments meaningful: the compute-optimal policy is knowable, and you can measure whether a router actually routes tier-0 traffic to shallow paths.

### Label mechanics

- Fraud is observed via **chargebacks with reporting delay** ~ Gamma (median ~25 days, long tail to 120); events near the end of the window are label-censored.
- **Label noise**: 10–15% of true fraud is never reported (false-negative labels); a small rate of erroneous chargebacks on legit events.
- Exports include both `label_reported` (+ `report_ts`) and `label_true`. Models train on reported labels with maturity filtering; evaluation may use true labels — the gap quantifies the cost of label noise, and the delay mechanics force correct temporal-split hygiene.
- **Auxiliary targets** exported per event where applicable: decline code, dispute flag, chargeback reason code, simple-rule-engine hits (velocity rule, geo rule) — fodder for auxiliary heads.

## 3. Schema and Outputs

```
data/
├── transactions/           # partitioned parquet, ordered by ts within customer shard
│   event_id, ts, customer_id, card_id, merchant_id, amount, currency,
│   mcc, channel, entry_mode, device_id, ip_geohash, merchant_geohash,
│   is_declined, decline_code, rule_hits
├── entities/
│   customers.parquet       # archetype*, home_geo, signup_ts, demographics
│   merchants.parquet       # mcc, geo, name, birth_ts, death_ts, chain_id
│   cards.parquet, devices.parquet
├── labels/
│   labels.parquet          # event_id, label_reported, report_ts, chargeback_reason
└── ground_truth/           # NEVER shown to models; for evaluation only
    truth.parquet           # event_id, label_true, typology, campaign_id,
                            # difficulty_tier, signal_provenance
    campaigns.parquet       # campaign params, start/end, hijacked entities
    generator_config.yaml   # full resolved config + seed
```

`signal_provenance` records *why* an event is detectable (velocity | long_baseline | merchant_identity | merchant_metadata | relational_cpp | ramp_trajectory | none) — the key to the diagnostic evaluation matrix (§6). Archetype ids in `customers.parquet` are ground-truth-adjacent; keep them out of the modelling feature set by default (config flag).

## 4. Package Design

```
fraud/
├── plan.md                  # this file
├── pyproject.toml           # uv; deps: numpy, polars, pyarrow, scipy, pyyaml, pytest
├── fraudgen/
│   ├── config.py            # dataclasses + YAML loading; every knob documented
│   ├── world/
│   │   ├── archetypes.py    # archetype definitions and sampling
│   │   ├── entities.py      # customer/merchant/card/device generation, merchant lifecycle
│   │   └── names.py         # merchant name grammar
│   ├── processes/
│   │   ├── intensity.py     # diurnal/weekly/payday/Hawkes intensity machinery
│   │   ├── legit.py         # per-customer legit event stream generation
│   │   └── amounts.py       # amount models incl. point masses, inflation
│   ├── fraud/
│   │   ├── base.py          # Campaign interface: hijack(world) -> events + truth tags
│   │   ├── stolen_card.py, ato.py, cpp.py, merchant_fraud.py,
│   │   ├── bustout.py, first_party.py, novel.py
│   ├── labels.py            # chargeback delay, label noise, aux targets, rule engine
│   ├── concepts.py          # §7: concept definitions of record, concept computation
│   │                        #     during generation, example-set stratification,
│   │                        #     resimulate() counterfactual API
│   ├── export.py            # parquet writers, partitioning, schemas (incl. concepts/)
│   ├── generate.py          # orchestrator: world -> legit streams -> campaigns -> labels -> export
│   └── validate/
│       ├── stats.py         # marginal/stat checks (§6.1)
│       ├── baselines.py     # baseline model suite (§6.2)
│       └── report.py        # HTML validation report
├── configs/
│   ├── small.yaml           # ~1M events, 10K customers — CI / laptop iteration
│   ├── default.yaml         # ~10M events, 100K customers
│   └── ablations/*.yaml     # per-signal off-switches (see below)
└── tests/
```

**Per-signal ablation switches** (the feature that makes this a *testbed* rather than just a dataset): every planted signal has a config flag that removes or neutralizes it (e.g., `ato.baseline_lookback: 0` makes ATO detectable from recent context alone; `cpp.enabled: false`; `merchant_fraud.fresh_merchant_bias: 0`). Generating matched dataset pairs (signal on/off, same seed elsewhere) lets the downstream experimenter prove that, say, the SSM-hybrid's win comes specifically from long-baseline signals.

## 5. Scale and Determinism

- **Customer-sharded generation**: legit streams are independent per customer → embarrassingly parallel, seeded per shard (`hash(seed, shard_id)`), so any subset regenerates identically. Cross-customer structures (CPP cohorts, campaign victim sets, merchant lifecycle) are decided in a **global planning pass first** (cheap, entity-level), then shards consume the plan. This preserves determinism and parallelism.
- Vectorized generation with numpy/polars within shards; no per-event Python loops except where point-process logic demands (Hawkes thinning can be vectorized per customer-day).
- Streaming parquet writes per shard; target ≥1M events/min/core at default config so the 1B-event regime is an overnight multicore job, not a rewrite.
- Two-phase output: shards write locally sorted files; a final pass builds the partitioned layout (by date) expected by training pipelines.

## 6. Validation Suite (definition of done)

The generator is done when `fraudgen validate --config default.yaml` produces a report showing:

### 6.1 Statistical realism
- Amount distributions per MCC ~ lognormal with expected point masses; Zipf slope of merchant popularity within tolerance; Δt distribution heavy-tailed with session structure (Hawkes branching visible in autocorrelation); diurnal/weekly intensity profiles as configured; fraud rate within target per segment; label-delay distribution matches spec.
- **Leakage checks**: no single raw feature achieves AUC > 0.75 for fraud on its own; fraud rate not trivially predicted by `customer_id` or `merchant_id` alone in the test window (novel-entity fraud makes memorization fail as intended).

### 6.2 Learnability and separation (baseline suite)
Train three reference models with strict temporal splits + maturity filtering:
1. **Logistic regression** on raw event fields — should sit near the low end (catches tier-2 velocity only crudely).
2. **XGBoost + hand-engineered features** (velocity counters, customer aggregates, merchant aggregates) — solid mid baseline; the "must-beat" for any transformer.
3. **Small causal transformer** (event-token, ~1M params, last-128-events window) — should beat XGBoost overall, specifically on `signal_provenance ∈ {long_baseline, ramp_trajectory}` events *within its window*, and should visibly degrade on those tiers when its window is shortened.

Required separations (assert in the report):
- Transformer > XGBoost > LR overall (AP and recall@0.5% FPR), with the transformer's edge concentrated in the provenance tiers designed for it.
- Shortening the transformer window degrades ATO/nurture recall but not card-testing recall (validates the long-history planting).
- Turning off a signal via its ablation config collapses the corresponding provenance-tier recall for all models (validates that the signal, not an artifact, drives performance).
- First-party fraud recall ≈ base rate for all models (validates the Bayes floor).
- All models near-ceiling on tier-0 (validates cascade/early-exit headroom).

### 6.3 Diagnostic evaluation protocol (shipped as a utility)
`fraudgen.eval` provides: temporal split + label-maturity filtering helpers, metrics (AP, recall@FPR, per-typology and per-provenance recall, calibration ECE), and the **technique × planted-signal matrix report** — the artifact the whole testbed exists to produce.

## 7. Concept & Explainability Layer

The generator already *has* the latent state that high-level concepts describe (travel episodes, Hawkes sessions, campaign phases); this section makes that state a first-class, exported, intervenable concept layer conforming to conceptlab's data contract.

### 7.1 Concept taxonomy

- **Level 0 — identity/row concepts** (computed from the event row by the shared DSL):
  `card_not_present` (channel=CNP), `amount_gt_500`, `atm_withdrawal` (MCC class), `foreign_country` (merchant_geo ≠ cardholder home country), `night_transaction`, `new_merchant_for_customer`, `micro_amount` (< $2), `fenceable_mcc`, `is_declined`.
- **Level 1 — behavioral/window concepts** (derived from generator latent state or trailing windows):
  `short_burst` (Hawkes session with ≥k events in Δt — includes both legit sessions and card-testing), `on_holiday` (travel episode latent active), `unusual_country` (country outside the customer's historical geo distribution), `velocity_spike` (rate ≫ customer baseline), `new_device`, `dormancy_break`, `spend_ramp` (trailing-window spend trend), `first_visit_burst` (several new merchants in short window).
- **Level 2 — typology concepts:** each campaign typology (§2) is itself a sequence-scoped concept (`card_testing_phase`, `ato_takeover`, `nurture_phase`, `bustout_spike`, ...), true exactly where the campaign's ground-truth tags already apply.

Every level-1/2 concept has a documented **definition of record**: either a DSL formula over rows/windows or a named generator latent. Concept values are computed *during generation* (the generator knows its own state — no post-hoc inference).

### 7.2 Decorrelated controls (required, not optional)

Each high-level concept must occur **both with and without fraud**, at planted quotas: bursts from sales/travel days (no fraud), holidays without fraud (already natural — enforce quota), velocity spikes from legitimate shopping sessions, spend ramps from genuine life changes. Symmetrically, where possible, fraud occurs without the concept (slow-paced card misuse). Validation asserts per-concept |corr(concept, fraud)| ≤ configured ceiling *within concept example sets*. Without this, every CAV trained on these concepts is secretly a fraud detector and the whole explainability exercise silently collapses.

### 7.3 Counterfactual re-simulation (new generator requirement)

API: `resimulate(customer_id, window, toggles, same_noise=True)` — regenerate a customer's stream with a latent toggled (holiday off, campaign removed, burst suppressed) while reusing the same random draws elsewhere. This is what makes model-level ground-truth attribution computable for latent concepts (conceptlab tier-3). Design consequence: per-customer noise streams must be **replayable** (counter-based RNG keyed by (seed, customer, process, event-index)) — cheap if built in from the start, a rewrite if not. Campaign injection must be expressible as a *removable overlay* for the same reason.

### 7.4 Exports (conceptlab contract)

Added to §3's layout:

```
├── concepts/
│   ├── concepts.parquet         # (event_id | window_id, concept_id, value, level)
│   ├── concept_graph.json       # definitions of record (DSL + latent references)
│   └── concept_sets/{concept}/  # pos/neg example manifests, stratified per §7.2
└── ground_truth/
    └── attribution_gt.parquet   # tiers 1–3 where computable (nullable), incl.
                                 # pivotal sets and paired-counterfactual deltas
```

`events` (the model-input schema) remains a strict structural subset — concept columns can never leak into training inputs.

### 7.5 Validation additions

- **Concept detectability audit:** for each concept, a probe on the reference transformer's activations (layer × position sweep) — exported so explanation results are always conditioned on decodability.
- **Correlation report:** concept × concept and concept × fraud correlation matrices, with the §7.2 ceilings asserted.
- **Counterfactual smoke test:** `resimulate` with no toggles reproduces the original stream bit-for-bit; toggling `on_holiday` changes geo/MCC mix only within the episode window.

## 8. Implementation Order

1. Config system + **counter-based replayable RNG** (`hash(seed, customer, process, index)` — required by §7.3, must be the substrate from day one) + entity/world generation (`world/`), with stats checks for merchant Zipf and archetype diversity.
2. Legit event processes (`processes/`) — point-process and habit machinery, with **latent episode state (travel, sessions) tracked explicitly** so §7.1 level-1 concepts are direct reads; validate Δt/session/seasonality stats. Verify `resimulate` no-op reproduces streams bit-for-bit here, before any fraud exists.
3. Labels/aux-target machinery + export layer including **`concepts/` exports** (§7.4); run `small.yaml` end-to-end with zero fraud — level-0/1 concepts and their decorrelated-control quotas (§7.2) are validated on purely legit data first.
4. Typologies in order of structural novelty: stolen-card (1) → ATO (2) → merchant fraud (4) → CPP (3) → bust-out (5) → first-party (6) → novel (7). Each lands with its truth tags, ablation switch, **level-2 concept export, removable-overlay counterfactual support**, and a unit test on its signature statistics.
5. Validation suite: stats report, baseline suite (LR/XGBoost/small transformer), **concept detectability audit + correlation report** (§7.5).
6. Attribution ground truth: pivotal sets and paired-counterfactual deltas for the reference transformer (`attribution_gt.parquet`), conforming to conceptlab `CONTRACT.md`.
7. Tune signal strengths until §6.2 separations hold on `default.yaml`; freeze `v1` config; document every knob in `configs/default.yaml` comments.

**Non-goals for v1** (note as extension hooks, don't build): P2P transfer graphs and money-mule chains, adversarial fraud that adapts to a deployed model's decisions, multi-currency FX realism, graph exports for GNN baselines.
