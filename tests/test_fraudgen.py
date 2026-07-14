"""Tests for the fraud generator: determinism, decorrelation, Bayes floor, export."""

import numpy as np

from fraudgen.generate import (GenConfig, generate, CONCEPT_NAMES, TYPOLOGY_DEFINING)


def _data(n=3000, seed=0):
    return generate(GenConfig(n_sequences=n, seq_len=16, seed=seed))


def test_determinism():
    a, b = _data(seed=7), _data(seed=7)
    assert np.array_equal(a.y, b.y)
    assert np.array_equal(a.concepts, b.concepts)
    assert np.allclose(a.numeric["amount"], b.numeric["amount"])


def test_attribution_gt_matches_typology_defining():
    d = _data()
    for i in np.where(d.y == 1)[0][:200]:
        t = d.typology[i]
        defining = set(TYPOLOGY_DEFINING[t])
        got = {CONCEPT_NAMES[k] for k in np.where(d.attribution_gt[i])[0]}
        assert got == defining, f"{t}: {got} != {defining}"


def test_first_party_is_behaviorally_normal():
    # first-party fraud has no defining concepts (the Bayes floor)
    assert TYPOLOGY_DEFINING["first_party"] == []


def test_decorrelated_controls_are_weakly_correlated():
    d = _data(n=6000)
    y = d.y
    corr = {n: abs(np.corrcoef(d.concepts[:, k], y)[0, 1])
            for k, n in enumerate(CONCEPT_NAMES)}
    # null/control concepts occur in legit windows too -> weak correlation
    assert corr["on_holiday"] < 0.2, corr["on_holiday"]
    assert corr["night_local"] < 0.2, corr["night_local"]
    assert corr["round_amount"] < 0.15, corr["round_amount"]
    # a genuine verification signal correlates strongly
    assert corr["cvv_failure"] > 0.3


def test_every_concept_has_input_deps():
    from fraudgen.generate import CONCEPT_INPUT_DEPS
    from fraudgen.export import NUMERIC_COLS, CATEGORICAL_COLS
    fields = set(NUMERIC_COLS) | set(CATEGORICAL_COLS)
    for n in CONCEPT_NAMES:
        assert n in CONCEPT_INPUT_DEPS, n
        for f, scope in CONCEPT_INPUT_DEPS[n]:
            assert f in fields, (n, f)
            assert scope == "decision" or scope == "history" or scope == "all" \
                or scope.startswith("window:"), (n, scope)


def test_most_concepts_land_in_band():
    from fraudgen.validate import validate
    v = validate(_data(n=6000))
    assert v["n_in_band"] >= 0.85 * v["n_concepts"], (v["n_in_band"], v["n_concepts"])


def test_no_single_feature_leakage():
    from fraudgen.validate import validate
    v = validate(_data(n=4000))
    assert v["max_leakage"] < 0.8, v["max_leakage"]


def test_export_roundtrip(tmp_path):
    import pandas as pd
    from fraudgen.export import export
    d = _data(n=800)
    out = export(d, tmp_path / "ds")
    ev = pd.read_parquet(out / "events.parquet")
    assert ev["seq_id"].nunique() == 800
    assert set(["amount", "dt", "channel", "mcc", "country"]).issubset(ev.columns)
    lab = pd.read_parquet(out / "labels.parquet")
    assert lab["fraud"].sum() == d.y.sum()
