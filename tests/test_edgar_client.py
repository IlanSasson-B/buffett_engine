"""Tests de src/edgar_client.py con HTTP simulado (sin red)."""
from __future__ import annotations

import os
import time
from unittest.mock import MagicMock, patch

import pytest

from src.db import EdgarCache
from src.edgar_client import EdgarClient, RateLimiter, SecRequestError

FAKE_TICKERS_JSON = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1018724, "ticker": "AMZN", "title": "Amazon.com Inc"},
}


@pytest.fixture(autouse=True)
def _set_user_agent(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Test Agent test@example.com")


@pytest.fixture
def client(tmp_path):
    cache = EdgarCache(db_path=tmp_path / "cache.sqlite")
    return EdgarClient(cache=cache)


def _mock_response(json_payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_payload
    resp.raise_for_status.side_effect = None
    return resp


def test_missing_user_agent_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    cache = EdgarCache(db_path=tmp_path / "cache.sqlite")
    client = EdgarClient(cache=cache)
    with pytest.raises(RuntimeError):
        client._user_agent()


def test_resolve_cik_maps_ticker(client):
    with patch("src.edgar_client.requests.get", return_value=_mock_response(FAKE_TICKERS_JSON)) as mock_get:
        cik = client.resolve_cik("AAPL")
    assert cik == "320193"
    mock_get.assert_called_once()


def test_resolve_cik_unknown_ticker_raises(client):
    with patch("src.edgar_client.requests.get", return_value=_mock_response(FAKE_TICKERS_JSON)):
        with pytest.raises(KeyError):
            client.resolve_cik("NOPE")


def test_resolve_cik_uses_cache_on_second_call(client):
    with patch("src.edgar_client.requests.get", return_value=_mock_response(FAKE_TICKERS_JSON)) as mock_get:
        client.resolve_cik("AAPL")
        client.resolve_cik("AMZN")
    # el primer llamado llena la caché (in-memory _cik_map) y el db cache;
    # solo debió haber una solicitud HTTP real para ambos resolves.
    assert mock_get.call_count == 1


def test_get_company_facts_uses_disk_cache_across_instances(tmp_path):
    db_path = tmp_path / "cache.sqlite"
    payload = {"facts": {"us-gaap": {}}}

    cache1 = EdgarCache(db_path=db_path)
    client1 = EdgarClient(cache=cache1)
    with patch("src.edgar_client.requests.get") as mock_get:
        mock_get.side_effect = [
            _mock_response(FAKE_TICKERS_JSON),
            _mock_response(payload),
        ]
        os.environ["SEC_USER_AGENT"] = "Test Agent test@example.com"
        result1 = client1.get_company_facts("AAPL")
    assert result1 == payload

    # segunda instancia, misma base de datos -> no debe pegarle a la red
    cache2 = EdgarCache(db_path=db_path)
    client2 = EdgarClient(cache=cache2)
    with patch("src.edgar_client.requests.get") as mock_get2:
        result2 = client2.get_company_facts("AAPL")
    mock_get2.assert_not_called()
    assert result2 == payload


def test_rate_limiter_enforces_min_interval():
    limiter = RateLimiter(max_per_second=5)  # 0.2s de intervalo mínimo
    start = time.monotonic()
    limiter.wait()
    limiter.wait()
    limiter.wait()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.2 * 2 - 0.02  # tolerancia pequeña por scheduling


def test_retries_on_429_then_succeeds(client):
    responses = [
        _mock_response({}, status_code=429),
        _mock_response({}, status_code=429),
        _mock_response(FAKE_TICKERS_JSON, status_code=200),
    ]
    with patch("src.edgar_client.requests.get", side_effect=responses):
        with patch("time.sleep"):  # no esperar de verdad en el test (tenacity + rate limiter)
            cik = client.resolve_cik("AAPL")
    assert cik == "320193"


def test_gives_up_after_max_attempts(client):
    bad_response = _mock_response({}, status_code=503)
    with patch("src.edgar_client.requests.get", return_value=bad_response):
        with patch("time.sleep"):
            with pytest.raises(SecRequestError):
                client.resolve_cik("AAPL")


# --- CIK predecesores (XOM) ---------------------------------------------------

from src.edgar_client import load_predecessors, merge_company_facts


def test_merge_keeps_observations_from_both_ciks():
    def facts(val):
        return {"cik": val, "facts": {"us-gaap": {"Assets": {"units": {"USD": [{"val": val}]}}}}}

    merged = merge_company_facts(facts(2), [facts(1)])
    assert merged["cik"] == 2
    assert [o["val"] for o in merged["facts"]["us-gaap"]["Assets"]["units"]["USD"]] == [2, 1]


def test_xom_predecessor_is_configured():
    assert load_predecessors()["2115436"] == ["34088"]
