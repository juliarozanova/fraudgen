"""Validation of a generated fraud dataset.

Checks the dataset is a usable testbed: fraud rate and typology mix, per-concept
correlation with the label (the decorrelation controls), single-feature leakage,
and a baseline-model separation (logistic on decision-event features vs a
gradient-boosted model on window aggregates) — the "must-beat" reference for any
transformer architecture.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .generate import CONCEPT_NAMES, FraudData


def _decision_features(d: FraudData) -> np.ndarray:
    """Raw decision-event features (no concepts) — the model-input surface."""
    dp = -1
    feats = [d.numeric["amount"][:, dp], d.numeric["dt"][:, dp]]
    for c in ("channel", "mcc", "country", "device", "declined"):
        feats.append(d.categorical[c][:, dp].astype(float))
    feats.append((d.categorical["country"][:, dp] != d.home_country).astype(float))
    return np.stack(feats, axis=1)


def _window_aggregates(d: FraudData) -> np.ndarray:
    """Hand-engineered window features — the GBM baseline surface."""
    amt, dt = d.numeric["amount"], d.numeric["dt"]
    base = _decision_features(d)
    agg = [amt.mean(1), amt.max(1), (dt < 0.25).sum(1).astype(float),
           d.categorical["declined"].sum(1).astype(float),
           np.array([len(set(row)) for row in d.categorical["country"]], float)]
    return np.concatenate([base, np.stack(agg, 1)], axis=1)


def validate(d: FraudData, seed: int = 0) -> dict:
    y = d.y
    n = len(y)
    cut = int(0.7 * n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    tr, te = perm[:cut], perm[cut:]

    # per-concept correlation with fraud (decorrelation audit)
    concept_corr = {}
    for k, name in enumerate(CONCEPT_NAMES):
        c = d.concepts[:, k]
        concept_corr[name] = float(np.corrcoef(c, y)[0, 1]) if c.std() > 0 else 0.0

    # single-feature leakage: best AUC of any raw decision feature
    X = _decision_features(d)
    leak = {}
    fnames = ["amount", "dt", "channel", "mcc", "country", "device", "declined", "foreign"]
    for j, fn in enumerate(fnames):
        try:
            a = roc_auc_score(y, X[:, j])
            leak[fn] = float(max(a, 1 - a))
        except Exception:
            leak[fn] = float("nan")

    # baselines
    def _fit(Xf):
        clf = LogisticRegression(max_iter=500).fit(Xf[tr], y[tr])
        p = clf.predict_proba(Xf[te])[:, 1]
        return float(roc_auc_score(y[te], p)), float(average_precision_score(y[te], p))
    lr_auc, lr_ap = _fit(X)
    gbm = HistGradientBoostingClassifier(max_iter=150).fit(_window_aggregates(d)[tr], y[tr])
    pg = gbm.predict_proba(_window_aggregates(d)[te])[:, 1]
    gbm_auc, gbm_ap = float(roc_auc_score(y[te], pg)), float(average_precision_score(y[te], pg))

    # per-typology recall @ fixed alert budget (top 5% scored) for the GBM
    thr = np.quantile(pg, 0.95)
    alert = pg >= thr
    typ_recall = {}
    for t_ in np.unique(d.typology[te]):
        if t_ == "legit":
            continue
        m = d.typology[te] == t_
        typ_recall[str(t_)] = float(alert[m].mean()) if m.sum() else 0.0

    return {
        "n": n, "fraud_rate": float(y.mean()),
        "typology_counts": {str(k): int((d.typology == k).sum()) for k in np.unique(d.typology)},
        "concept_corr": concept_corr,
        "leakage": leak, "max_leakage": float(max(leak.values())),
        "baselines": {"logistic_decision": {"auc": lr_auc, "ap": lr_ap},
                      "gbm_window": {"auc": gbm_auc, "ap": gbm_ap}},
        "typology_recall_at_5pct": typ_recall,
    }
