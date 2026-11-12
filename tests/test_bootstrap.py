"""Tests de src/ml/bootstrap.py: estimación puntual, IC, esquemas de
remuestreo agrupado y comparaciones pareadas."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.ml.bootstrap import bootstrap_metrics, resample_weights


def _panel(n_companies=20, n_years=10, seed=0):
    rng = np.random.default_rng(seed)
    companies = np.repeat(np.arange(n_companies), n_years)
    years = np.tile(np.arange(2010, 2010 + n_years), n_companies)
    y = rng.integers(0, 2, size=len(companies)).astype(float)
    good = np.clip(y * 0.6 + rng.normal(0.2, 0.15, size=len(y)), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, size=len(y))
    return y, good, noise, companies, years


def test_point_estimate_matches_sklearn():
    y, good, _, companies, years = _panel()
    result = bootstrap_metrics(y, {"good": good}, companies, years, n_boot=50)
    assert result["models"]["good"]["auc"]["estimate"] == pytest.approx(roc_auc_score(y, good))


def test_ci_brackets_estimate_and_separates_good_from_noise():
    y, good, noise, companies, years = _panel()
    result = bootstrap_metrics(
        y, {"good": good, "noise": noise}, companies, years, n_boot=300,
        comparisons=[("good", "noise")],
    )
    good_auc = result["models"]["good"]["auc"]
    assert good_auc["ci_low"] <= good_auc["estimate"] <= good_auc["ci_high"]
    diff = result["comparisons"]["good - noise"]["auc"]
    assert diff["ci_low"] > 0
    assert diff["share_a_not_better"] < 0.05


def test_two_way_weights_are_product_of_cluster_counts():
    companies = np.array(["A", "A", "B", "B"])
    years = np.array([2010, 2011, 2010, 2011])
    w = resample_weights(companies, years, years, "two_way", np.random.default_rng(1))
    # cada fila = (veces de su empresa) × (veces de su año): enteros ≥ 0
    assert np.all(w >= 0)
    assert np.allclose(w, np.round(w))
    # filas de la misma empresa y mismo año comparten peso
    w_company = resample_weights(companies, np.zeros(4), years, "two_way", np.random.default_rng(1))
    assert w_company[0] == w_company[1] and w_company[2] == w_company[3]


def test_cohort_scheme_resamples_whole_cohorts():
    cohorts = np.array(["2010", "2010", "2011", "2011", "2012"])
    w = resample_weights(cohorts, cohorts, cohorts, "cohort", np.random.default_rng(3))
    assert w[0] == w[1] and w[2] == w[3]


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        resample_weights(np.array([1]), np.array([1]), np.array([1]), "nope", np.random.default_rng(0))


def test_reproducible_with_seed():
    y, good, _, companies, years = _panel()
    a = bootstrap_metrics(y, {"good": good}, companies, years, n_boot=100, seed=7)
    b = bootstrap_metrics(y, {"good": good}, companies, years, n_boot=100, seed=7)
    assert a["models"]["good"]["auc"] == b["models"]["good"]["auc"]
