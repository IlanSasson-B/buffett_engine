"""Tests de src/company.py: alcance, motivos de rechazo, enlace al 10-K y errores."""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from src.company import CannotReport, annual_filing, clean_ticker, deposits_to_assets, explain_error, load_company
from src.edgar_client import MissingUserAgent, SecRequestError, TickerNotFound


def _obs(val, end="2025-12-31", form="10-K"):
    return {"end": end, "val": val, "form": form, "filed": "2026-02-20"}


def _facts(**tags):
    return {"facts": {"us-gaap": {tag: {"units": {"USD": [obs]}} for tag, obs in tags.items()}}}


def _client(sic="2080", facts=None, forms=("10-K",), report_date="2025-12-31"):
    client = MagicMock()
    n = len(forms)
    client.get_submission.return_value = {
        "cik": "0000021344", "name": "TEST CO", "sic": sic, "sicDescription": "Something",
        "filings": {"recent": {
            "form": list(forms), "reportDate": [report_date] * n, "filingDate": ["2026-02-20"] * n,
            "accessionNumber": ["0001628280-26-010047"] * n, "primaryDocument": ["test-20251231.htm"] * n,
        }},
    }
    client.get_company_facts.return_value = facts if facts is not None else _facts(Assets=_obs(100.0))
    return client


@pytest.mark.parametrize("text, ticker", [(" ko ", "KO"), ("brk.b", "BRK-B"), ("BF-B", "BF-B")])
def test_clean_ticker(text, ticker):
    assert clean_ticker(text) == ticker


@pytest.mark.parametrize("text", ["", "A B", "<script>", "KO;", "TOOLONGNAME"])
def test_clean_ticker_rejects_what_is_not_a_ticker(text):
    with pytest.raises(CannotReport, match="not a ticker"):
        clean_ticker(text)


@pytest.mark.parametrize("sic, kind", [("6021", "a bank"), ("6036", "a bank"), ("6331", "an insurance company"), ("6324", "an insurance company")])
def test_banks_and_insurers_are_out_of_scope_before_downloading_figures(sic, kind):
    client = _client(sic=sic)
    with pytest.raises(CannotReport, match=f"out of scope: it is {kind}"):
        load_company(client, "JPM")
    client.get_company_facts.assert_not_called()


def test_a_bank_with_another_industry_code_is_found_by_its_deposits():
    facts = _facts(Assets=_obs(100.0), Deposits=_obs(28.0))
    with pytest.raises(CannotReport, match="deposits are 28%"):
        load_company(_client(sic="6211", facts=facts), "GS")


def test_old_deposits_do_not_make_a_company_a_bank():
    # GE reportó depósitos hasta 2014, cuando tenía un banco
    facts = _facts(Assets=_obs(100.0), Deposits=_obs(60.0, end="2014-12-31"))
    assert deposits_to_assets(facts) is None
    assert load_company(_client(sic="3600", facts=facts), "GE")["warnings"] == []


def test_other_financial_companies_are_allowed_with_a_warning():
    assert "financial or real-estate" in load_company(_client(sic="6798"), "AMT")["warnings"][0]


def test_foreign_company_and_company_without_10k():
    empty = {"facts": {"ifrs-full": {}}}
    with pytest.raises(CannotReport, match="files 20-F"):
        load_company(_client(facts=empty, forms=("20-F", "6-K")), "TSM")
    with pytest.raises(CannotReport, match="has no 10-K"):
        load_company(_client(facts=empty, forms=("N-CSR",)), "SPY")


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


def test_missing_companyfacts_is_no_10k_but_other_http_errors_are_not_hidden():
    client = _client(forms=("N-CSR",))
    client.get_company_facts.side_effect = _http_error(404)
    with pytest.raises(CannotReport, match="has no 10-K"):
        load_company(client, "SPY")
    client.get_company_facts.side_effect = _http_error(403)
    with pytest.raises(requests.HTTPError):
        load_company(client, "KO")


def test_annual_filing_links_the_10k_of_the_reported_year():
    client = _client()
    filing = annual_filing(load_company(client, "KO"), client.get_company_facts("KO"), 2025, today=date(2026, 6, 1))
    assert filing["period_end"] == "2025-12-31" and filing["is_document"] and filing["warnings"] == []
    assert filing["url"] == "https://www.sec.gov/Archives/edgar/data/21344/000162828026010047/test-20251231.htm"


def test_annual_filing_warns_about_newer_or_old_data():
    newer = _client(report_date="2026-12-31")
    filing = annual_filing(load_company(newer, "KO"), newer.get_company_facts("KO"), 2025, today=date(2027, 3, 1))
    assert not filing["is_document"] and "type=10-K" in filing["url"] and "newer 10-K" in filing["warnings"][0]
    old = _client()
    filing = annual_filing(load_company(old, "KO"), old.get_company_facts("KO"), 2025, today=date(2028, 1, 1))
    assert "may no longer describe" in filing["warnings"][0]


@pytest.mark.parametrize("exc, text", [
    (TickerNotFound("x"), "not in the SEC's list"), (MissingUserAgent("x"), "SEC_USER_AGENT"),
    (requests.ConnectionError(), "could not be reached"), (requests.Timeout(), "could not be reached"),
    (SecRequestError("429"), "busy"), (_http_error(403), "refused"), (_http_error(400), "(400)"),
    (CannotReport("own text"), "own text"), (IndexError("boom"), "unexpected problem"),
])
def test_explain_error(exc, text):
    message = explain_error("ZZZ", exc)
    assert text in message and "boom" not in message
