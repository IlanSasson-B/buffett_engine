"""Tests de scripts/compare_industry_rule.py."""
from scripts.compare_industry_rule import color_changes


def _run(rating, verdict, plain="green"):
    return {"companies": {"X": {"ratings": {"rnd": rating, "roe": "green"}, "ratings_without_industry": {"rnd": plain, "roe": "green"},
                                "verdict": verdict, "verdict_without_industry": verdict}}}


def test_lists_metric_and_verdict_changes_only():
    assert color_changes(_run("red", "yellow"), _run("red", "yellow")) == []
    assert color_changes(_run("red", "yellow"), _run("green", "green")) == [
        {"ticker": "X", "metric": "rnd", "old": "red", "new": "green"},
        {"ticker": "X", "metric": "VERDICT", "old": "yellow", "new": "green"},
    ]


def test_compares_with_and_without_industry():
    run = _run("red", "yellow", plain="green")
    assert color_changes(run, run, "_without_industry") == [{"ticker": "X", "metric": "rnd", "old": "red", "new": "green"}]
