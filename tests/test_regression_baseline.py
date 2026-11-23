"""Verificaciones 10-K y conteos de etiquetas contra la foto base (CLAUDE.md).

Si falla: el cambio alteró una verificación o un conteo. Revisar cada diferencia
y, solo si está justificada, `python -m scripts.check_regression --accept "motivo"`.
"""
from __future__ import annotations

import json

import pytest

from scripts import check_regression as cr
from scripts.verify_10k import CACHE, SETS


def test_engine_matches_the_regression_baseline():
    filings = [CACHE / f"{t}_{d}.htm" for cfg in SETS.values() for t, _, d in cfg["filings"]]
    if not all(f.exists() for f in filings):
        pytest.skip("local 10-K cache missing: run python -m scripts.check_regression once with network")
    diff = cr.differences(json.loads(cr.BASELINE.read_text()), cr.snapshot())
    assert not diff, "\n".join(diff[:40])


def test_differences_detects_changed_added_and_removed_entries():
    before = {"verification": {"a": "MATCH", "b": "MATCH"}, "labels": {"X": {"labelled": 10}}}
    after = {"verification": {"a": "MISMATCH", "c": "MATCH"}, "labels": {"X": {"labelled": 8}}}
    assert len(cr.differences(before, after)) == 4
    assert cr.differences(before, before) == []


def test_accept_requires_a_reason(monkeypatch):
    monkeypatch.setattr(cr, "snapshot", lambda: {"verification": {}, "labels": {}, "metric_values": {}})
    assert cr.main(["--accept"]) == 2
    assert cr.main(["--accept", "  "]) == 2
