"""Quién es la empresa y si el motor puede analizarla. Los motivos de rechazo son
mensajes para el usuario (en inglés, como el reporte)."""
from __future__ import annotations

import functools
import json
import re
from datetime import date
from pathlib import Path

import requests

from src.edgar_client import EdgarClient, MissingUserAgent, SecRequestError, TickerNotFound
from src.normalizer import annual_rows, load_tag_map
from src.sectors import load_sic_sectors, sector_for

SCOPE_PATH = Path(__file__).resolve().parent.parent / "config" / "out_of_scope.json"
TICKER_PATTERN = re.compile(r"^[A-Z0-9]{1,6}([.-][A-Z0-9]{1,3})?$")
FOREIGN_FORMS = ("20-F", "40-F")
ANNUAL_FORMS = ("10-K", "10-KT", "10-K405")
STALE_DAYS = 550  # un año fiscal más el plazo de entrega del 10-K, con holgura


class CannotReport(Exception):
    """La empresa no se puede analizar; el texto se muestra tal cual al usuario."""


@functools.lru_cache(maxsize=1)
def load_scope() -> dict:
    return json.loads(SCOPE_PATH.read_text(encoding="utf-8"))


def clean_ticker(text: str) -> str:
    """Mayúsculas y punto de clase a guion (BRK.B → BRK-B, como en la SEC)."""
    ticker = text.strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise CannotReport(f"“{text.strip()}” is not a ticker symbol. Use something like KO, MSFT or HEI.A.")
    return ticker.replace(".", "-")


def _sic_number(submission: dict) -> int | None:
    sic = str(submission.get("sic") or "")
    return int(sic) if sic.isdigit() else None


def excluded_by_sic(sic: int | None) -> str | None:
    for rule in load_scope()["excluded_sic"]:
        if sic is not None and rule["from"] <= sic <= rule["to"]:
            return rule["kind"]
    return None


def _latest_annual(facts: dict, tag: str) -> tuple[str, float] | None:
    units = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
    annual = [o for o in units if str(o.get("form", "")).startswith("10-K")]
    if not annual:
        return None
    best = max(annual, key=lambda o: (o["end"], o.get("filed", "")))
    return best["end"], float(best["val"])


def deposits_to_assets(facts: dict) -> float | None:
    """Depósitos / activos del último cierre; None si no reporta depósitos en ese cierre."""
    deposits, assets = _latest_annual(facts, load_scope()["deposits_tag"]), _latest_annual(facts, "Assets")
    if deposits is None or assets is None or deposits[0] != assets[0] or assets[1] <= 0:
        return None
    return deposits[1] / assets[1]


def _recent_filings(submission: dict) -> list[dict]:
    recent = submission.get("filings", {}).get("recent", {})
    keys = ("form", "reportDate", "filingDate", "accessionNumber", "primaryDocument")
    return [dict(zip(keys, values)) for values in zip(*(recent.get(k, []) for k in keys))]


def load_company(client: EdgarClient, ticker: str) -> dict:
    """Perfil de la empresa. Lanza CannotReport si está fuera de alcance o no hay 10-K."""
    ticker = clean_ticker(ticker)
    submission = client.get_submission(ticker)
    name = submission.get("name") or ticker
    sic = _sic_number(submission)

    def out_of_scope(kind: str, why: str) -> CannotReport:
        return CannotReport(
            f"{name} ({ticker}) is out of scope: it is {kind} ({why}). Its financial statements are built "
            "differently and these thresholds do not apply to it."
        )

    kind = excluded_by_sic(sic)
    if kind:
        raise out_of_scope(kind, f"SEC industry code {sic}, {submission.get('sicDescription')}")

    forms = {f["form"] for f in _recent_filings(submission)}
    foreign = [f for f in FOREIGN_FORMS if f in forms]
    no_10k = CannotReport(
        f"{name} ({ticker}) files {foreign[0]} annual reports as a foreign company, not 10-K. Only 10-K filers can be analyzed."
        if foreign else
        f"{name} ({ticker}) has no 10-K with structured data at the SEC. Funds, very new listings and "
        "companies that never filed a 10-K cannot be analyzed."
    )
    try:
        facts = client.get_company_facts(ticker)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise no_10k from exc
        raise
    if _latest_annual(facts, "Assets") is None:
        raise no_10k

    scope = load_scope()
    share = deposits_to_assets(facts)
    if share is not None and share >= scope["deposits_to_assets_min"]:
        raise out_of_scope("a bank", f"customer deposits are {share:.0%} of its assets")

    warnings = []
    if sic is not None and scope["warning_sic"]["from"] <= sic <= scope["warning_sic"]["to"]:
        warnings.append(
            f"This is a financial or real-estate company ({submission.get('sicDescription')}). The thresholds were "
            "written for operating businesses: read its colors with extra care."
        )
    sector = sector_for(ticker, sic)
    return {
        "ticker": ticker,
        "cik": str(submission.get("cik") or client.resolve_cik(ticker)).lstrip("0"),
        "name": name,
        "sic": sic,
        "industry": submission.get("sicDescription") or None,
        "sector": None if sector == load_sic_sectors().get("default", "Other") else sector,
        "warnings": warnings,
        "filings": [f for f in _recent_filings(submission) if f["form"] in ANNUAL_FORMS],
    }


def annual_filing(company: dict, facts: dict, fiscal_year: int, today: date | None = None) -> dict:
    """Cierre fiscal del último año del reporte, enlace a su 10-K y avisos de datos viejos."""
    rows = annual_rows(facts, "total_assets", load_tag_map())
    rows = rows[rows["fiscal_year"] == fiscal_year] if not rows.empty else rows
    period_end = None if rows.empty else str(rows["end"].iloc[-1])
    listing = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={company['cik']}&type=10-K"
    out = {"period_end": period_end, "filed": None, "url": listing, "is_document": False, "warnings": []}
    if period_end is None:
        return out
    for filing in company["filings"]:
        if filing["reportDate"] == period_end and filing["primaryDocument"]:
            accession = filing["accessionNumber"].replace("-", "")
            out.update(
                filed=filing["filingDate"], is_document=True,
                url=f"https://www.sec.gov/Archives/edgar/data/{company['cik']}/{accession}/{filing['primaryDocument']}",
            )
            break
    newer = [f for f in company["filings"] if f["reportDate"] and f["reportDate"] > period_end]
    age = ((today or date.today()) - date.fromisoformat(period_end)).days
    if newer:
        out["warnings"].append(
            f"A newer 10-K (period ended {newer[0]['reportDate']}) was filed, but its figures are not in this report yet."
        )
    elif age > STALE_DAYS:
        out["warnings"].append(f"The last annual figures available are from {period_end}: they may no longer describe the company.")
    return out


def explain_error(ticker: str, exc: Exception) -> str:
    """Mensaje claro para el usuario; el detalle técnico se muestra aparte."""
    if isinstance(exc, CannotReport):
        return str(exc)
    if isinstance(exc, TickerNotFound):
        return (
            f"{ticker} is not in the SEC's list of US-listed companies. Check the symbol; "
            "delisted and foreign-only tickers are not in that list."
        )
    if isinstance(exc, MissingUserAgent):
        return "The SEC contact (SEC_USER_AGENT) is missing from the .env file, so no data can be requested."
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return "The SEC could not be reached. Check your internet connection and try again."
    if isinstance(exc, SecRequestError):
        return "The SEC is busy or limiting requests right now. Wait a minute and try again."
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        if status == 403:
            return "The SEC refused the request. Check that SEC_USER_AGENT in the .env file has a real name and email."
        return f"The SEC answered with an error ({status})."
    return f"The report for {ticker} could not be built because of an unexpected problem."
