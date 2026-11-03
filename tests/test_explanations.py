"""Tests de src/explanations.py."""
from __future__ import annotations

from src.explanations import get_explanation, load_explanations
from src.scorer import load_benchmarks


def test_every_scored_metric_has_an_explanation():
    benchmarks = load_benchmarks()
    explanations = load_explanations()
    for metric_key in benchmarks:
        explanation = get_explanation(metric_key, explanations)
        assert explanation["label"], f"{metric_key} missing a label"
        assert explanation["what_it_means"], f"{metric_key} missing what_it_means"
        assert explanation["why_buffett_cares"], f"{metric_key} missing why_buffett_cares"


def test_unknown_metric_returns_fallback_without_error():
    explanation = get_explanation("not_a_real_metric", {})
    assert explanation["label"] == "not_a_real_metric"
    assert explanation["what_it_means"] is None
