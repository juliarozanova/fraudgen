# fraudgen v3 — evaluation & analysis on branch `claude/synthetic-data-generator-review-lvy4jn`

This document records the remediation of every issue raised in the v2 critique, with
before/after numbers. All v3 numbers come from the default config
(`GenConfig(seed=0)`: 1,200 customers, 360 days, **386,655 events**, true fraud rate
**0.59%**, reported 0.55%), validated with a **temporal split at day 270**, training on
*reported* labels and evaluating on *true* labels. Reproduce with:

```bash
uv run fraudgen --out data/default_v3 --transformer
uv run python eval/audit_v3.py data/default_v3      # re-runs the original critique audit
uv run --extra dev pytest                            # 16 regression tests
```

Typology counts (true fraud events): card_testing 359, stolen_card_cnp 318,
account_takeover 265, enumeration_attack 242, cpp_cashout 217, counterfeit_pos 213,
bust_out 185, first_party 179, lost_stolen_pos 172, slow_stolen_card 118 (novel,
test-window only).

## The three disqualifying v2 defects — before / after

| defect (v2, measured) | v3 (measured) |
|---|---|
| **Deterministic leakage**: P(fraud \| cvv=fail) = **1.000**, likewise avs=fail, tds=fail, entry=magstripe; a one-line rule caught ~48% of fraud at 0% FPR | Every verification failure has a legitimate twin (CVV typos 1.5% of legit CNP, AVS 2.5%, 3DS 1.5%, magstripe terminals 1%, guest checkout 10%, device rotation, hotel wifi). Max concept precision **0.166**, max single-category precision **0.19** (ip=8), enforced by a precision-ceiling audit (<0.6) that the old AUC-only check could not see. Tested per-feature in `test_no_deterministic_feature_leakage`. |
| **Attribution GT was a typology template** that mismatched realized concepts on 27–73% of events — faithful methods penalized | `attribution_gt.parquet` now exports per event: `defines` (template), `value` (realized), **`defines_realized`** (the grading target), and **`cf_value` / `cf_delta`** — the concept value recomputed against the campaign-free resimulated stream. Realized fire rates are printed in the report per typology; sparsity is now *semantics*, not error (only the first ATO event genuinely has a "new device"). Per-episode consistency tested. |
| **First-party "Bayes floor" separable at AUC 0.803** because innocent behaviors were planted only in non-fraud windows | First-party fraud is a pure **label overlay on the customer's own unmodified events**; all counterfactual deltas are exactly 0 by construction (tested). A **customer-disjoint** discriminator scores **AUC 0.561** (an event-level split would still cheat by fingerprinting customers — the validator itself had to be fixed for this). First-party recall at every budget: **0.00** for all models. |

## (a) Transformer-testbed issues

| # | v2 | v3 | evidence |
|---|---|---|---|
| a1 long-range structure | i.i.d. 24-event windows, no customer identity | Continuous per-customer streams (~320 events/customer over 360 days); every event a decision point with full history | `test_ts_hour_dt_coherence`; feature builder takes `lookback` |
| a2 signal at decision event only | 5 of 7 typologies rewrote the last row | Multi-event episodes: testing burst → hours-later cashout, ATO probe → escalation, CPP breach → weeks-later cashout, bust-out nurture → 2-week ramp → account vanishes | campaign code in `generate.py`; `test_cpp_cohort_structure` |
| a3 leakage | P(fraud\|·)=1.0 features | see table above | `eval/audit_v3.py` |
| a4 fraud rate 16% | 80× too high | **0.59%** event-level; metrics moved to AP, recall@0.5% FPR, recall@1% alert budget | validation.json |
| a5 no entities | no merchants at all | 424 Zipf merchants + ATMs, births mid-window, habit sets, subscriptions; fraud cash-outs biased to fresh/tail merchants; **CPP cohorts** give a real relational signal (recall 1.0 once exploited — the strongest planted signal, as designed) | `world.py`; provenance matrix |
| a6 no time | no timestamps, random split | Real timestamps; `hour` derived from `ts` (dt/hour coherent, units documented); **temporal split**; chargeback delay ~Γ(2, 12d), 12% never reported, false chargebacks; only **67.5%** of test-window fraud is reported by end of window; reported-vs-oracle training gap 0.014 AUC | `test_label_mechanics` |
| a7 nuisance realism | memoryless dt, iid hour | Diurnal×payday×weekend intensity, Hawkes-style session children, subscriptions (periodic fixed amounts — a low-entropy target), point masses (x.99, round tens, ATM multiples of 20), travel episodes with coherent geo/MCC shifts | `test_subscription_periodicity` |
| a8 no testbed machinery | none | Per-event `provenance` + `tier`; per-typology ablation switches (`--disable`); GBM lookback ablation; **causal transformer baseline actually trained** (~150k params, torch) | provenance matrix below |
| a9 scale | 8k windows | 387k events in ~23s generation; validation+transformer ~3min | run logs |

**Baseline separation (test window, trained on reported labels, scored on true):**

| model | AUC | AP | recall@0.5%FPR | recall@1% budget |
|---|---|---|---|---|
| logistic (decision event) | 0.929 | 0.296 | 0.366 | 0.416 |
| GBM lookback 8 | 0.934 | 0.684 | 0.710 | 0.710 |
| GBM lookback 64 | 0.941 | 0.669 | 0.707 | 0.707 |
| GBM (oracle labels) | 0.956 | 0.752 | 0.745 | 0.740 |
| transformer lookback 8 | 0.954 | 0.550 | 0.599 | 0.610 |
| transformer lookback 32 | 0.942 | 0.523 | 0.574 | 0.592 |

**Provenance × technique matrix (recall @ 1% budget, GBM-64):** velocity 1.00,
relational_cpp 1.00, long_baseline 1.00, geo_velocity 0.94, point_anomaly 0.97,
ramp_trajectory 0.57, **novel_pattern 0.00**, none (first-party) 0.00.

The **novel-typology gap is the headline**: `slow_stolen_card` appears only after the
cutoff with an inverted signature (slow pace, plausible amounts, verification passes) —
supervised recall **0.00 vs 0.93** mean on known typologies. Exactly the planned
punishment for pattern memorization; only the logistic baseline (which never learned
burst patterns) catches any of it (0.43).

## (b) Interpretability issues

| # | v2 | v3 |
|---|---|---|
| b1 no causal model | label-first template stamping, edgeless "graph" | Latent-first generation (travel/session/device/campaign latents → observables); campaigns are removable overlays; `concept_graph.json` carries defining sets, input deps, provenance/tier vocab, `gradeable` flags, units |
| b2 template GT | mismatch up to 73% | `defines_realized` + per-event `cf_delta`; report shows realized fire rates per typology |
| b3 no counterfactual semantics | "defining" = authorial convention | `cf_delta` = value − value(clean history + same decision row). First-party: all zeros (tested). Injected fraud: 46% of events carry ≥1 non-zero delta (row-level L0 concepts are shared with the counterfactual by construction; the deltas live in the window/history concepts the campaign context changed). card_testing vs enumeration_attack templates now differ (micro amounts vs MCC hammering) |
| b4 resimulate() missing | README claimed it; single RNG stream made it impossible | `Dataset.resimulate(cid, travel=…, device_upgrade=…, campaigns=…)` — per-process keyed draws, positionally consumed. **No-op is bit-exact; campaign removal leaves every clean event identical; travel-off changes only in-episode fields** (all three tested) |
| b5 decorrelation collapse | 4 concepts were perfect fraud proxies | 30/30 concepts inside **strict** bands (padding removed), precision ceiling enforced, max within-manifest label corr **0.000** (concept example sets are label-matched, so a CAV trained on them cannot be a fraud detector) |
| b6 Bayes floor broken | AUC 0.803 | AUC 0.561, customer-disjoint (see above) |
| b7 input-deps wrong | `known` set unexported; `account_young` ungradeable but graded | `customers.parquet` + `ground_truth/customers_latent.parquet` export everything definitions need; `account_young`, `on_holiday`, `unusual_country` flagged `gradeable: false` |
| b8 missing contract artifacts | none | `concept_sets/manifests.json` (label-matched pos/neg, within-set corr reported), attribution GT with cf columns, per-concept decodability probes (lowest: gift_card_mcc 0.64 … most ≥ 0.85) |
| b9 collinear defining sets | ungradable credit assignment | Distinct templates + realized/cf columns allow per-concept grading; episode semantics distinguish "campaign caused burst" from "this row is CNP" |

## Honest remaining gaps (ranked)

1. **The GBM lookback ablation does not yet separate on `long_baseline`** (recall 1.00 at
   both 8 and 64 at a 1% budget). ATO remains catchable from short windows because the
   device/ip novelty plus a large CNP amount is enough even with 8 events of context;
   the tuning round (device rotation, softer ATO tells) narrowed but did not open the
   gap at this alert budget. The knob and the metric exist; closing this is a
   signal-strength tuning loop (plan.md §7's "tune until separations hold"), best done
   against a stricter budget (0.1%) where ranking depth matters.
2. **Single-feature tree AUC for `ip` is 0.818** (plan target < 0.75). This is a
   *ranking* artifact of the guest/foreign ip categories, not a precision leak
   (P(fraud|ip=8) = 0.19); diluting further means making guest checkout the majority of
   legit CNP, which trades realism for the metric. Documented rather than gamed.
3. **The stock transformer baseline does not beat the GBM** (AP 0.55 vs 0.68). The v2
   report asserted the opposite ordering without training anything; v3 measures it.
   This is the testbed's purpose: the headroom (novel typology, ramp trajectory, CPP
   at stricter budgets) is where a better sequence model should win.
4. `ramp_trajectory` (bust-out) recall saturates around 0.57–0.73 — appropriately hard,
   but per-episode *early* detection (during nurture) is not yet scored; the labels
   exist to add it.
5. Scale ceiling ~1M events/run (pure-Python concept loop); merchant name grammars,
   merchant-side bust-out, 1B-event regime remain out of scope, stated in the README.

## Verdict against the original two questions

**(a) as a tabular time-series transformer evaluation set:** now usable. Real temporal
structure with coherent clocks, realistic imbalance, label maturity dynamics, entity
structure with a relational (CPP) signal, per-provenance diagnostics, ablation
switches, a novel-typology generalization probe that supervised baselines fail
completely, and an actually-trained transformer reference. Remaining weakness: the
long-context advantage is planted but not yet *demonstrated* by the shipped ablation
(gap #1).

**(b) as causally grounded interpretability data:** the contract is now trustworthy.
Ground truth is event-level and counterfactually defined (noise-matched resimulation,
tested bit-exact), concepts are decorrelated by construction *and* by audit (strict
bands + precision ceiling + label-matched manifests), non-gradeable concepts are
flagged instead of silently misleading, and the definitions of record are recomputable
from the exports. The first-party floor and the all-zero cf_delta property give
attribution methods a genuine null control.
