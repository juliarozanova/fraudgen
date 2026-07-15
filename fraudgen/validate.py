"""Validation of a generated fraud dataset (v3).

Everything the critique demanded, asserted or reported in one dict:

* **temporal** train/test split at ``cfg.cutoff_day`` (never a random split),
  training on *reported* labels, evaluating on *true* labels — the maturity gap
  is part of the report;
* baseline separation: logistic on the decision event vs GBM on trailing-window
  aggregates, with a **lookback ablation** (short vs long window) that isolates
  the long-baseline typologies (ATO, bust-out, CPP);
* **leakage audit v2**: per-feature shallow-tree AUC *and* per-category
  precision (the v2 AUC-only audit missed P(fraud|cvv=fail)=1.0 completely);
* strict concept correlation bands (no padding) plus a global **precision
  ceiling** — a concept above it is a de-facto label leak whatever its corr;
* the **first-party floor check**: a discriminator between first-party fraud
  and legit events must sit near AUC 0.5, otherwise "undetectable by
  construction" is false;
* per-typology / per-provenance recall at a fixed alert budget, novel-typology
  generalization gap, defining-concept realized fire rates, decorrelated
  concept example-set manifests, and per-concept decodability probes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def _gbm(seed):
    # log-loss saturates under ~0.5% positives with sklearn defaults (scores
    # collapse to 0 with massive ties); balance + regularize instead.
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, min_samples_leaf=50,
        l2_regularization=1.0, class_weight="balanced", random_state=seed)

from .generate import (CONCEPT_NAMES, CORR_BANDS, PRECISION_CEILING,
                       TYPOLOGY_DEFINING, Dataset)
from .world import CHANNELS

DECISION_FEATURES = ["log_amount", "log_dt", "hour", "channel", "entry", "mcc",
                     "country", "device", "ip", "cvv", "avs", "tds", "pin",
                     "decline", "foreign", "account_age", "txn_index",
                     "merchant_first_gap", "merchant_cnt"]
CATEGORICAL_FEATURES = ["channel", "entry", "mcc", "country", "device", "ip",
                        "cvv", "avs", "tds", "pin", "decline"]
HISTORY_FEATURES = ["n_prior", "n_6min", "n_2h", "n_24h", "uniq_country",
                    "uniq_device", "uniq_ip", "uniq_merchant", "country_seen",
                    "device_seen", "ip_seen", "merchant_seen", "cvv_fails_k",
                    "declines_k", "mean_logamt_k", "max_logamt_k", "z_k",
                    "spend_10d_k", "dt_prev_cp", "cp_country_change"]


def build_features(d: Dataset, lookback: int = 64):
    """Observable, causal features. History aggregates use at most the trailing
    `lookback` events — the knob that separates short- from long-baseline
    detectability."""
    ev = d.events
    n = len(ev)
    home = np.array([c.home for c in d.world.customers])
    signup = np.array([c.signup_day for c in d.world.customers])
    cid = ev["customer_id"].to_numpy()
    ts = ev["ts"].to_numpy()
    amt = np.log(np.maximum(ev["amount"].to_numpy(), 0.01))
    merch = ev["merchant"].to_numpy()

    # merchant first-seen (min ts over data: <= current ts, hence causal) and
    # train-window volume (the popularity a model could actually estimate)
    first_seen = pd.Series(ts).groupby(merch).transform("min").to_numpy()
    train_cnt = pd.Series(merch[ts < d.cfg.cutoff_day]).value_counts()
    m_cnt = np.log1p(pd.Series(merch).map(train_cnt).fillna(0).to_numpy())

    dec = np.zeros((n, len(DECISION_FEATURES)))
    dec[:, 0] = amt
    dec[:, 1] = np.log1p(ev["dt"].to_numpy())
    dec[:, 2] = ev["hour"].to_numpy()
    for j, c in enumerate(["channel", "entry", "mcc", "country", "device", "ip",
                           "cvv", "avs", "tds", "pin", "decline"]):
        dec[:, 3 + j] = ev[c].to_numpy()
    dec[:, 14] = (ev["country"].to_numpy() != home[cid]).astype(float)
    dec[:, 15] = ts - signup[cid]
    dec[:, 17] = ts - first_seen
    dec[:, 18] = m_cnt

    hist = np.zeros((n, len(HISTORY_FEATURES)))
    order_ok = True
    for c_id, idx in pd.Series(np.arange(n)).groupby(cid):
        ii = idx.to_numpy()
        t = ts[ii]
        a = amt[ii]
        co = ev["country"].to_numpy()[ii]
        de = ev["device"].to_numpy()[ii]
        ipp = ev["ip"].to_numpy()[ii]
        me = merch[ii]
        cv = ev["cvv"].to_numpy()[ii]
        dc = ev["decline"].to_numpy()[ii]
        ch = ev["channel"].to_numpy()[ii]
        m = len(ii)
        last_cp = -1
        for j in range(m):
            lo = max(0, j - lookback)
            sl = slice(lo, j)
            tw, aw = t[sl], a[sl]
            k = j - lo
            row = hist[ii[j]]
            row[0] = k
            if k:
                row[1] = (tw > t[j] - 0.1 / 24).sum()
                row[2] = (tw > t[j] - 2.0 / 24).sum()
                row[3] = (tw > t[j] - 1.0).sum()
                row[4] = len(np.unique(co[sl]))
                row[5] = len(np.unique(de[sl]))
                row[6] = len(np.unique(ipp[sl]))
                row[7] = len(np.unique(me[sl]))
                row[8] = float(co[j] in co[sl])
                row[9] = float(de[j] in de[sl])
                row[10] = float(ipp[j] in ipp[sl])
                row[11] = float(me[j] in me[sl])
                row[12] = (cv[sl] == 2).sum()
                row[13] = (dc[sl] != 0).sum()
                row[14] = aw.mean()
                row[15] = aw.max()
                sd = aw.std()
                row[16] = (a[j] - aw.mean()) / (sd + 0.05)
                in10 = tw > t[j] - 10.0
                row[17] = np.exp(aw[in10]).sum() if in10.any() else 0.0
            if ch[j] != CHANNELS["CNP"]:
                if last_cp >= lo:
                    row[18] = (t[j] - t[last_cp]) * 24.0
                    row[19] = float(co[j] != co[last_cp])
                else:
                    row[18] = 999.0
                last_cp = j
            else:
                row[18] = 999.0
        dec[ii, 16] = np.arange(m)
    X = np.concatenate([dec, hist], axis=1)
    names = DECISION_FEATURES + HISTORY_FEATURES
    return X, names


def _metrics(y, p, typ, prov, budget=0.01):
    auc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    r_at_fpr = float(np.interp(0.005, fpr, tpr))
    thr = np.quantile(p, 1 - budget)
    alert = p >= thr
    typ_recall = {str(t): float(alert[typ == t].mean())
                  for t in np.unique(typ) if t != "legit" and (typ == t).sum() >= 5}
    prov_recall = {str(t): float(alert[(prov == t) & (y == 1)].mean())
                   for t in np.unique(prov[y == 1]) if ((prov == t) & (y == 1)).sum() >= 5}
    return {"auc": auc, "ap": ap, "recall_at_0.5pct_fpr": r_at_fpr,
            "recall_at_budget": float(alert[y == 1].mean()),
            "typology_recall": typ_recall, "provenance_recall": prov_recall}


def validate(d: Dataset, lookbacks=(8, 64), seed: int = 0,
             with_transformer: bool = False) -> dict:
    ev = d.events
    y = ev["label_true"].to_numpy()
    y_rep = ev["label_reported"].to_numpy()
    ts = ev["ts"].to_numpy()
    typ = ev["typology"].to_numpy()
    prov = ev["provenance"].to_numpy()
    cut = d.cfg.cutoff_day
    tr, te = ts < cut, ts >= cut
    base = float(y.mean())
    out = {"n_events": len(ev), "n_customers": d.cfg.n_customers,
           "fraud_rate_true": base, "fraud_rate_reported": float(y_rep.mean()),
           "cutoff_day": cut, "n_train": int(tr.sum()), "n_test": int(te.sum()),
           "typology_counts": {str(k): int(v) for k, v in
                               pd.Series(typ[y == 1]).value_counts().items()}}

    # ---- concept audit: strict bands + precision ceiling --------------------
    C = d.concepts
    band, n_in = {}, 0
    for k, name in enumerate(CONCEPT_NAMES):
        c = C[:, k]
        corr = float(np.corrcoef(c, y)[0, 1]) if c.std() > 0 else 0.0
        lo, hi = CORR_BANDS[name]
        prec = float(y[c == 1].mean()) if (c == 1).sum() else 0.0
        in_band = bool(lo <= abs(corr) <= hi)          # strict: no padding
        n_in += in_band
        band[name] = {"corr": corr, "abs_corr": abs(corr), "lo": lo, "hi": hi,
                      "in_band": in_band, "prevalence": float(c.mean()),
                      "precision": prec, "lift": prec / base if base else 0.0,
                      "leak": bool(prec > PRECISION_CEILING)}
    out["concept_band"] = band
    out["n_in_band"] = n_in
    out["n_concepts"] = len(CONCEPT_NAMES)
    out["max_concept_precision"] = max(v["precision"] for v in band.values())
    out["concept_leaks"] = [k for k, v in band.items() if v["leak"]]

    # ---- realized defining-concept fire rates (the GT-consistency audit) ----
    fire = {}
    for t, defs in TYPOLOGY_DEFINING.items():
        m = typ == t
        if not m.sum() or not defs:
            continue
        fire[t] = {c: float(C[m, CONCEPT_NAMES.index(c)].mean()) for c in defs}
    out["defining_fire_rate"] = fire

    # ---- features + leakage audit v2 -----------------------------------------
    X, names = build_features(d, lookback=max(lookbacks))
    tree_auc, cat_prec = {}, {}
    for j, fn in enumerate(names[: len(DECISION_FEATURES)]):
        xt = X[:, j:j + 1]
        try:
            clf = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(xt[tr], y[tr])
            p = clf.predict_proba(xt[te])[:, 1]
            a = roc_auc_score(y[te], p)
            tree_auc[fn] = float(max(a, 1 - a))
        except Exception:
            tree_auc[fn] = float("nan")
        if fn in CATEGORICAL_FEATURES:
            vals, cnts = np.unique(X[:, j], return_counts=True)
            for v, cnt in zip(vals, cnts):
                if cnt >= 100:
                    pr = float(y[X[:, j] == v].mean())
                    key = f"{fn}={int(v)}"
                    cat_prec[key] = {"support": int(cnt), "precision": pr}
    out["leakage_tree_auc"] = tree_auc
    out["max_leakage_tree_auc"] = float(np.nanmax(list(tree_auc.values())))
    worst = max(cat_prec.items(), key=lambda kv: kv[1]["precision"]) if cat_prec else None
    out["category_precision_worst"] = {"feature": worst[0], **worst[1]} if worst else None
    out["max_category_precision"] = worst[1]["precision"] if worst else 0.0

    # ---- baselines (temporal split, trained on REPORTED labels) --------------
    dcols = len(DECISION_FEATURES)
    baselines = {}
    lr = _logistic().fit(X[tr][:, :dcols], y_rep[tr])
    p = lr.predict_proba(X[te][:, :dcols])[:, 1]
    baselines["logistic_decision"] = _metrics(y[te], p, typ[te], prov[te])
    for lb in sorted(lookbacks):
        Xk, _ = (X, names) if lb == max(lookbacks) else build_features(d, lookback=lb)
        g = _gbm(seed).fit(Xk[tr], y_rep[tr])
        p = g.predict_proba(Xk[te])[:, 1]
        baselines[f"gbm_lookback_{lb}"] = _metrics(y[te], p, typ[te], prov[te])
    # maturity gap: same GBM trained on true labels (oracle)
    g_true = _gbm(seed).fit(X[tr], y[tr])
    p = g_true.predict_proba(X[te])[:, 1]
    baselines["gbm_oracle_labels"] = _metrics(y[te], p, typ[te], prov[te])
    out["baselines"] = baselines
    out["label_maturity"] = {
        "train_fraud_reported_by_end": float(y_rep[tr & (y == 1)].mean()),
        "test_fraud_reported_by_end": float(y_rep[te & (y == 1)].mean()),
        "auc_reported_vs_oracle_gap": baselines["gbm_oracle_labels"]["auc"]
        - baselines[f"gbm_lookback_{max(lookbacks)}"]["auc"]}

    if with_transformer:
        from .transformer_baseline import run_transformer
        tf = run_transformer(d, seed=seed)
        if tf is not None:
            out["baselines"].update(tf)

    # ---- first-party floor check (customer-disjoint split!) ------------------
    # An event-level random split lets a model fingerprint the few first-party
    # *customers* (account_age encodes signup day) instead of detecting fraud;
    # the indistinguishability claim must be tested across customers.
    fp = typ == "first_party"
    legit = y == 0
    mask = fp | legit
    if fp.sum() >= 20:
        rng = np.random.default_rng(seed)
        cids = ev["customer_id"].to_numpy()
        cust_all = np.unique(cids)
        te_cust = set(rng.choice(cust_all, size=len(cust_all) // 3, replace=False).tolist())
        in_te = np.array([c in te_cust for c in cids])
        trm, tem = mask & ~in_te, mask & in_te
        if fp[trm].sum() >= 10 and fp[tem].sum() >= 10:
            gg = _gbm(seed).fit(X[trm], fp[trm].astype(int))
            pfp = gg.predict_proba(X[tem])[:, 1]
            out["first_party_vs_legit_auc"] = float(roc_auc_score(fp[tem].astype(int), pfp))
        else:
            out["first_party_vs_legit_auc"] = float("nan")
    else:
        out["first_party_vs_legit_auc"] = float("nan")

    # ---- novel-typology generalization ---------------------------------------
    nb = baselines[f"gbm_lookback_{max(lookbacks)}"]["typology_recall"]
    known = [v for k, v in nb.items() if k not in d.cfg.novel_typologies
             and k != "first_party"]
    out["novel_gap"] = {"novel_recall": {t: nb.get(t) for t in d.cfg.novel_typologies},
                        "known_mean_recall": float(np.mean(known)) if known else None}

    # ---- decorrelated example-set manifests -----------------------------------
    rng = np.random.default_rng(seed)
    manifests = {}
    eid = ev["event_id"].to_numpy()
    for k, name in enumerate(CONCEPT_NAMES):
        c = C[:, k]
        pos, neg = np.where(c == 1)[0], np.where(c == 0)[0]
        if len(pos) < 40 or len(neg) < 40:
            continue
        S = min(400, len(pos), len(neg))
        f_pos, l_pos = pos[y[pos] == 1], pos[y[pos] == 0]
        f_neg, l_neg = neg[y[neg] == 1], neg[y[neg] == 0]
        # identical fraud/legit counts on both sides -> label rate matched exactly
        kf = min(int(round(base * S)) + 1, len(f_pos), len(f_neg))
        nl = min(S - kf, len(l_pos), len(l_neg))
        if nl < 20:
            continue
        sets = {"pos": np.concatenate([rng.choice(f_pos, kf, replace=False),
                                       rng.choice(l_pos, nl, replace=False)]),
                "neg": np.concatenate([rng.choice(f_neg, kf, replace=False),
                                       rng.choice(l_neg, nl, replace=False)])}
        both = np.concatenate([sets["pos"], sets["neg"]])
        within = float(np.corrcoef(c[both], y[both])[0, 1]) if y[both].std() > 0 else 0.0
        manifests[name] = {"pos": eid[sets["pos"]].tolist(),
                           "neg": eid[sets["neg"]].tolist(),
                           "fraud_rate_pos": float(y[sets["pos"]].mean()),
                           "fraud_rate_neg": float(y[sets["neg"]].mean()),
                           "within_set_corr": within}
    out["manifests"] = manifests
    out["max_within_set_corr"] = max((abs(m["within_set_corr"])
                                      for m in manifests.values()), default=0.0)

    # ---- concept decodability probes (from the model-input feature surface) --
    probes = {}
    sub = rng.choice(len(ev), size=min(30000, len(ev)), replace=False)
    for k, name in enumerate(CONCEPT_NAMES):
        c = C[sub, k]
        if c.std() == 0:
            probes[name] = float("nan")
            continue
        c2_ = int(0.7 * len(sub))
        try:
            pr = _logistic().fit(X[sub][:c2_], c[:c2_])
            probes[name] = float(roc_auc_score(c[c2_:], pr.predict_proba(X[sub][c2_:])[:, 1]))
        except Exception:
            probes[name] = float("nan")
    out["concept_decodability"] = probes
    return out
