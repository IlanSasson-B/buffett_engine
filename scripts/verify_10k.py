"""Verifica el motor contra los documentos 10-K (HTML) publicados en EDGAR.

El valor "10-K" se lee de las tablas de los estados financieros del documento,
por rótulo de línea; no usa las etiquetas XBRL que usa el motor. El valor del
motor es el que calcula con lo publicado hasta la fecha de ese filing.

Salida: results/phase8a/10k_verification.csv y docs/phase8a_10k_verification.md

Uso: python -m scripts.verify_10k
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.edgar_client import EdgarClient
from src.normalizer import annual_rows, build_annual_table, fiscal_year_of, load_tag_map

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "filings"
OUT_CSV = ROOT / "results" / "phase8a" / "10k_verification.csv"
OUT_MD = ROOT / "docs" / "phase8a_10k_verification.md"

FILINGS = [
    ("WMT", "104169", "2024-01-31"), ("WMT", "104169", "2026-01-31"),
    ("JNJ", "200406", "2023-01-01"), ("JNJ", "200406", "2025-12-28"),
    ("DE", "315189", "2016-10-31"), ("DE", "315189", "2025-11-02"),
    ("KO", "21344", "2023-12-31"), ("KO", "21344", "2025-12-31"),
    ("XOM", "34088", "2023-12-31"), ("XOM", "34088", "2025-12-31"),
]
# (estado, columnas de años, textos que deben aparecer en los rótulos de la tabla)
STATEMENTS = {
    "IS": ("Consolidated Statement of Income", 3),
    "BS": ("Consolidated Balance Sheet", 2),
    "CF": ("Consolidated Statement of Cash Flows", 3),
}
TABLE_MARKERS = {
    "IS": {
        "WMT": [r"^net sales", r"membership", r"^diluted net income"], "JNJ": [r"^sales to customers", r"^earnings before provision"],
        "DE": [r"^finance and interest income", r"net income attributable to deere", r"^dividends declared"],
        "KO": [r"^net operating revenues", r"^equity income"], "XOM": [r"^sales and other operating revenue", r"^crude oil and product purchases", r"per common share"],
    },
    "BS": {
        "WMT": [r"^total current assets", r"redeemable noncontrolling"], "JNJ": [r"^total current assets", r"^total shareholders"],
        "DE": [r"^equipment on operating leases", r"^retained earnings"], "KO": [r"^total current assets", r"^treasury stock"],
        "XOM": [r"^total current assets", r"^earnings reinvested"],
    },
    "CF": {
        "WMT": [r"^net cash (provided by|used in) operating", r"^payments for property"], "JNJ": [r"^net cash flows from operating", r"^additions to property"],
        "DE": [r"^net cash provided by operating", r"^purchases of property", r"^repurchases of common", r"^dividends paid"],
        "KO": [r"^net cash provided by operating", r"^purchases of property"], "XOM": [r"^net cash provided by operating", r"^additions to property"],
    },
}
# campo del motor -> {empresa: (estado, rótulo(s), signo)}; varios rótulos se suman.
# None = el 10-K no presenta esa línea: el motor no debe inventarla.
F = {
    "revenue": {"WMT": ("IS", ["^total revenues"]), "JNJ": ("IS", ["^sales to customers"]), "DE": ("IS", ["^total$"]), "KO": ("IS", ["^net operating revenues"]), "XOM": ("IS", ["^total revenues and other income"])},
    "cost_of_revenue": {"WMT": ("IS", ["^cost of sales"]), "JNJ": ("IS", ["^cost of products sold"]), "DE": ("IS", ["^cost of sales"]), "KO": ("IS", ["^cost of goods sold"]), "XOM": None},
    "gross_profit": {"WMT": None, "JNJ": ("IS", ["^gross profit"]), "DE": None, "KO": ("IS", ["^gross profit"]), "XOM": None},
    "sga_expense": {"WMT": ("IS", ["^operating, selling, general"]), "JNJ": ("IS", ["^selling, marketing and admin"]), "DE": ("IS", ["^selling, administrative"]), "KO": ("IS", ["^selling, general and admin"]), "XOM": ("IS", ["^selling, general and admin"])},
    "research_and_development": {"WMT": None, "JNJ": ("IS", ["^research and development"]), "DE": ("IS", ["^research and development"]), "KO": None, "XOM": None},
    "interest_expense": {"WMT": ("IS", ["^debt$", "^finance lease"]), "JNJ": ("IS", ["^interest expense"]), "DE": ("IS", ["^interest expense"]), "KO": ("IS", ["^interest expense"]), "XOM": ("IS", ["^interest expense"])},
    "operating_income": {"WMT": ("IS", ["^operating income"]), "JNJ": None, "DE": None, "KO": ("IS", ["^operating income"]), "XOM": None},
    "pretax_income": {"WMT": ("IS", ["^income before income taxes"]), "JNJ": ("IS", ["^earnings before provision"]), "DE": ("IS", ["^income of consolidated group before"]), "KO": ("IS", ["^income before income taxes"]), "XOM": ("IS", ["^income .*before income taxes"])},
    "income_tax_expense": {"WMT": ("IS", ["^provision for income taxes"]), "JNJ": ("IS", ["^provision for taxes"]), "DE": ("IS", ["^provision for income taxes"]), "KO": ("IS", ["^income taxes"]), "XOM": ("IS", ["^income tax expense"])},
    "net_income": {"WMT": ("IS", ["net income attributable to walmart$"]), "JNJ": ("IS", ["^net earnings$"]), "DE": ("IS", ["^net income attributable to deere"]), "KO": ("IS", ["^net income attributable to shareowners"]), "XOM": ("IS", ["^net income .*attributable to exxonmobil"])},
    "eps_diluted": {"WMT": ("IS", ["^diluted net income per"]), "JNJ": ("IS", ["^total net earnings per share - diluted|^diluted"]), "DE": ("IS", ["^diluted"]), "KO": ("IS", ["^diluted net income per"]), "XOM": ("IS", ["diluted|assuming dilution"])},
    "receivables_net": {"WMT": ("BS", ["^receivables, net"]), "JNJ": ("BS", ["^accounts receivable"]), "DE": ("BS", ["^trade accounts and notes"]), "KO": ("BS", ["^trade accounts receivable"]), "XOM": ("BS", ["^notes and accounts receivable"])},
    "current_assets": {"WMT": ("BS", ["^total current assets"]), "JNJ": ("BS", ["^total current assets"]), "DE": None, "KO": ("BS", ["^total current assets"]), "XOM": ("BS", ["^total current assets"])},
    "current_liabilities": {"WMT": ("BS", ["^total current liabilities"]), "JNJ": ("BS", ["^total current liabilities"]), "DE": None, "KO": ("BS", ["^total current liabilities"]), "XOM": ("BS", ["^total current liabilities"])},
    "total_assets": {t: ("BS", ["^total assets"]) for t in ("WMT", "JNJ", "DE", "KO", "XOM")},
    "long_term_debt": {"WMT": ("BS", ["^long-term debt$"]), "JNJ": ("BS", ["^long-term debt"]), "DE": ("BS", ["^long-term borrowings"]), "KO": ("BS", ["^long-term debt"]), "XOM": ("BS", ["^long-term debt"])},
    "total_liabilities": {"WMT": ("BS", ["^total assets", "-^total (shareholders. )?equity", "-^redeemable noncontrolling"]), "JNJ": ("BS", ["^total liabilities$"]), "DE": ("BS", ["^total liabilities$"]), "KO": ("BS", ["^total assets", "-^total equity"]), "XOM": ("BS", ["^total liabilities$"])},
    "stockholders_equity": {"WMT": ("BS", ["^total walmart shareholders"]), "JNJ": ("BS", ["^total shareholders"]), "DE": ("BS", ["^total deere & company stockholders"]), "KO": ("BS", ["^equity attributable to shareowners"]), "XOM": ("BS", ["^exxonmobil share of equity"])},
    "retained_earnings": {"WMT": ("BS", ["^retained earnings"]), "JNJ": ("BS", ["^retained earnings"]), "DE": ("BS", ["^retained earnings"]), "KO": ("BS", ["^reinvested earnings"]), "XOM": ("BS", ["^earnings reinvested"])},
    "treasury_stock_value": {"WMT": None, "JNJ": ("BS", ["common stock held in treasury"]), "DE": ("BS", ["^common stock in treasury"]), "KO": ("BS", ["^treasury stock"]), "XOM": ("BS", ["^common stock held in treasury"])},
    "depreciation_and_amortization": {"WMT": ("CF", ["^depreciation and amort"]), "JNJ": ("CF", ["^depreciation and amort"]), "DE": ("CF", ["depreciation and amort"]), "KO": ("CF", ["^depreciation and amort"]), "XOM": ("CF", ["^depreciation and depletion"])},
    "operating_cash_flow": {"WMT": ("CF", ["^net cash provided by operating"]), "JNJ": ("CF", ["^net cash flows from operating"]), "DE": ("CF", ["^net cash provided by operating"]), "KO": ("CF", ["^net cash provided by operating"]), "XOM": ("CF", ["^net cash provided by operating"])},
    "investing_cash_flow": {t: ("CF", ["^net cash .*investing"]) for t in ("WMT", "JNJ", "DE", "KO", "XOM")},
    "financing_cash_flow": {t: ("CF", ["^net cash .*financ"]) for t in ("WMT", "JNJ", "DE", "KO", "XOM")},
    "capex": {"WMT": ("CF", ["^payments for property"]), "JNJ": ("CF", ["^additions to property"]), "DE": ("CF", ["^purchases of property"]), "KO": ("CF", ["^purchases of property"]), "XOM": ("CF", ["^additions to property"])},
    "stock_repurchases": {"WMT": ("CF", ["^purchase of company stock"]), "JNJ": ("CF", ["^repurchase of common"]), "DE": ("CF", ["^repurchases of common"]), "KO": ("CF", ["^purchases of stock for treasury"]), "XOM": ("CF", ["^common stock acquired"])},
}
ABSOLUTE = {"capex", "stock_repurchases", "treasury_stock_value"}


def parse_number(text: str) -> float | None:
    m = re.fullmatch(r"\$?\s*(\(?)\s*\$?\s*([\d,]+(?:\.\d+)?|\.\d+)\s*\)?", text.replace("\xa0", " ").strip())
    if not m:
        return None
    value = float(m.group(2).replace(",", ""))
    return -value if m.group(1) else value


def read_tables(path: Path) -> list[list[tuple[str, list[float]]]]:
    tables = []
    for table in BeautifulSoup(path.read_bytes(), "lxml").find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in ("$", ")", "%", "​")]
            if cells:
                rows.append((re.sub(r"\s+", " ", cells[0]), [n for n in map(parse_number, cells[1:]) if n is not None]))
        tables.append(rows)
    return tables


def find_statement(tables, markers: list[str], year_columns: int):
    for index, rows in enumerate(tables):
        labels = [label.lower() for label, _ in rows]
        if len(rows) >= 14 and all(any(re.search(m, l) for l in labels) for m in markers):
            # descarta versiones con columnas extra (segmentos, consolidación)
            widths = [len(v) for _, v in rows if v]
            if widths and pd.Series(widths).median() <= year_columns + 1:
                # flujo de efectivo partido en dos páginas: sigue en la tabla siguiente
                split = any("operating activities" in l for l in labels) and not any(re.search("net cash.*financ", l) for l in labels)
                return rows + [r for t in tables[index + 1 : index + 4] for r in t] if split else rows
    return None


def statement_value(rows, patterns: list[str], year_columns: int):
    total, used = 0.0, []
    for pattern in patterns:
        sign = -1 if pattern.startswith("-") else 1
        regex = pattern[1:] if sign < 0 else pattern
        match = next(((l, v) for l, v in rows if re.search(regex, l.lower()) and v), None)
        if match is None:
            if sign < 0 and "redeemable" in regex:
                continue
            return None, f"no row matches {regex!r}"
        label, values = match
        if len(values) < year_columns:
            return None, f"row {label!r} has {len(values)} values, expected {year_columns}"
        total += sign * values[-year_columns]
        used.append(("− " if sign < 0 else "") + label[:90] + f" = {values[-year_columns]:g}")
    return total, "; ".join(used)


def locate(client: EdgarClient, cik: str, report_date: str) -> dict:
    submission = client.get_submission(cik)
    blocks = [submission["filings"]["recent"]]
    for f in submission["filings"].get("files", []):
        blocks.append(client._cached_get(f"subfile:{f['name']}", "submissions", f"https://data.sec.gov/submissions/{f['name']}"))
    for block in blocks:
        for i, form in enumerate(block["form"]):
            if form == "10-K" and block["reportDate"][i] == report_date:
                accession = block["accessionNumber"][i].replace("-", "")
                return {"filed": block["filingDate"][i],
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{block['primaryDocument'][i]}"}
    raise LookupError(f"10-K not found: CIK {cik} {report_date}")


def download(client: EdgarClient, url: str, path: Path) -> None:
    if path.exists():
        return
    client.rate_limiter.wait()
    response = requests.get(url, headers={"User-Agent": client._user_agent()}, timeout=90)
    response.raise_for_status()
    path.write_bytes(response.content)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    client, tag_map, out = EdgarClient(), load_tag_map(), []
    for ticker, cik, report_date in FILINGS:
        filing = locate(client, cik, report_date)
        path = CACHE / f"{ticker}_{report_date}.htm"
        download(client, filing["url"], path)
        tables = read_tables(path)
        statements = {k: find_statement(tables, TABLE_MARKERS[k][ticker], n) for k, (_, n) in STATEMENTS.items()}
        facts = client.get_company_facts(ticker)
        fy = fiscal_year_of(report_date)
        table = build_annual_table(facts, tag_map, as_of=filing["filed"])
        for field, specs in F.items():
            spec = specs[ticker]
            engine = table[field].get(fy) if field in table.columns else None
            engine = None if engine is None or pd.isna(engine) else float(engine)
            rows = annual_rows(facts, field, tag_map, as_of=filing["filed"])
            tag = rows.loc[rows["fiscal_year"] == fy, "tag"].iloc[0] if not rows.empty and (rows["fiscal_year"] == fy).any() else ("derived" if engine is not None else "—")
            row = {"ticker": ticker, "fiscal_year": fy, "period_end": report_date, "filed": filing["filed"], "field": field,
                   "section": "", "line_in_10k": "", "value_10k": None, "value_engine": engine, "engine_tag": tag, "url": filing["url"]}
            if spec is None:
                row["line_in_10k"] = "line not presented in the statement"
                row["status"] = "OK (absent in both)" if engine is None else ("DERIVED (no 10-K line)" if tag == "derived" else "ENGINE VALUE, NO 10-K LINE")
            else:
                name, n = STATEMENTS[spec[0]]
                row["section"] = f"Item 8, {name}"
                if statements[spec[0]] is None:
                    row["status"], row["line_in_10k"] = "NOT READ", "statement table not found"
                else:
                    value, label = statement_value(statements[spec[0]], spec[1], n)
                    row["line_in_10k"] = label
                    if value is None:
                        row["status"] = "NOT READ"
                    else:
                        scale = 1.0 if field == "eps_diluted" else 1e6
                        value = abs(value) * scale if field in ABSOLUTE else value * scale
                        row["value_10k"] = value
                        unit = 0.005 if field == "eps_diluted" else 0.051e6
                        if engine is None:
                            row["status"] = "ENGINE MISSING"
                        else:
                            row["status"] = "MATCH" if abs(engine - value) <= unit else "MISMATCH"
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(OUT_CSV, index=False)
    print(df["status"].value_counts().to_string())
    render(df)


def fmt(x, field) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:.2f}" if field == "eps_diluted" else f"{x / 1e6:,.1f}"


def render(df: pd.DataFrame) -> None:
    lines = ["# Phase 8a — engine vs. 10-K documents", "",
             "Generated by `python -m scripts.verify_10k`; do not edit by hand. Values in USD millions (EPS in USD).",
             "The 10-K value is read from the statement tables of the filed HTML document, by line label. The engine",
             "value uses only data filed up to that 10-K's date. Match tolerance: the 10-K's own rounding.", "",
             "## Summary", "", df.groupby(["ticker", "fiscal_year", "status"]).size().unstack(fill_value=0).to_markdown(), ""]
    for (ticker, fy), g in df.groupby(["ticker", "fiscal_year"], sort=False):
        first = g.iloc[0]
        lines += [f"## {ticker} FY{fy} (period end {first.period_end}, filed {first.filed})", "", f"10-K: <{first.url}>", "",
                  "| Figure | Section | 10-K line | 10-K value | Engine value | Engine tag | Status | Link |", "|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.field} | {r.section or '—'} | {r.line_in_10k} | {fmt(r.value_10k, r.field)} | {fmt(r.value_engine, r.field)} | {r.engine_tag} | {r.status} | [10-K]({r.url}) |")
        lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
