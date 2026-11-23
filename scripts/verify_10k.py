"""Verifica el motor contra los documentos 10-K (HTML) publicados en EDGAR.

El valor "10-K" se lee de las tablas de los estados financieros del documento,
por rótulo de línea; no usa las etiquetas XBRL que usa el motor. El valor del
motor es el que calcula con lo publicado hasta la fecha de ese filing.

Salida: results/phase8a/10k_verification*.csv y docs/phase8a_10k_verification*.md

Uso: python -m scripts.verify_10k used|new|set3|set4 [sufijo]   (o: read <tanda>, solo el lado 10-K)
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
# Segunda tanda: empresas NO usadas para corregir el motor. Las líneas se eligieron
# leyendo los documentos, antes de ver los valores del motor. Regla de filings fijada
# antes de leer: el 10-K más reciente y el de tres años antes.
NEW_FILINGS = [
    ("PG", "80424", "2023-06-30"), ("PG", "80424", "2026-06-30"),
    ("HD", "354950", "2023-01-29"), ("HD", "354950", "2026-02-01"),
    ("PEP", "77476", "2022-12-31"), ("PEP", "77476", "2025-12-27"),
    ("CAT", "18230", "2022-12-31"), ("CAT", "18230", "2025-12-31"),
    ("LLY", "59478", "2022-12-31"), ("LLY", "59478", "2025-12-31"),
]
NEW_MARKERS = {
    "IS": {"PG": [r"^net sales", r"^earnings before income taxes", r"^diluted"], "HD": [r"^net sales", r"^gross profit", r"^diluted earnings per share"],
           "PEP": [r"^net revenue", r"^gross profit", r"^diluted"], "LLY": [r"^revenue", r"^marketing, selling", r"^diluted"], "CAT": [r"^total sales and revenues", r"^profit (\(loss\) )?per common share"]},
    "BS": {"PG": [r"^total current assets", r"^treasury stock"], "HD": [r"^total current assets", r"^treasury stock"], "PEP": [r"^total current assets", r"^repurchased common"],
           "LLY": [r"^total current assets", r"employee benefit trust"], "CAT": [r"^total current assets", r"^profit employed"]},
    "CF": {"PG": [r"^total operating activities", r"^capital expenditures"], "HD": [r"^net cash provided by operating", r"^capital expenditures"], "PEP": [r"^net cash provided by operating", r"^capital spending"],
           "LLY": [r"^net cash provided by operating", r"^purchases of property"], "CAT": [r"^net cash provided by .*operating", r"^capital expenditures"]},
}
IS_, BS_, CF_ = "IS", "BS", "CF"
NEW_FIELDS = {
    "revenue": {"PG": (IS_, ["^net sales"]), "HD": (IS_, ["^net sales"]), "PEP": (IS_, ["^net revenue"]), "CAT": (IS_, ["^total sales and revenues"]), "LLY": (IS_, ["^revenue"])},
    "cost_of_revenue": {"PG": (IS_, ["^cost of products sold"]), "HD": (IS_, ["^cost of sales"]), "PEP": (IS_, ["^cost of sales"]), "CAT": (IS_, ["^cost of goods sold"]), "LLY": (IS_, ["^cost of sales"])},
    "gross_profit": {"PG": None, "HD": (IS_, ["^gross profit"]), "PEP": (IS_, ["^gross profit"]), "CAT": None, "LLY": None},
    "sga_expense": {"PG": (IS_, ["^selling, general"]), "HD": (IS_, ["^selling, general"]), "PEP": (IS_, ["^selling, general"]), "CAT": (IS_, ["^selling, general"]), "LLY": (IS_, ["^marketing, selling"])},
    "research_and_development": {"PG": None, "HD": None, "PEP": None, "CAT": (IS_, ["^research and development"]), "LLY": (IS_, ["^research and development"])},
    "interest_expense": {"PG": (IS_, ["^interest expense"]), "HD": (IS_, ["^interest expense"]), "PEP": ("NOTE", ["^interest expense$"]), "CAT": (IS_, ["^interest expense of financial", "^interest expense excluding"]), "LLY": ("NOTE", ["^interest expense( on borrowings)?$"])},
    "operating_income": {"PG": (IS_, ["^operating income"]), "HD": (IS_, ["^operating income"]), "PEP": (IS_, ["^operating profit"]), "CAT": (IS_, ["^operating profit"]), "LLY": None},
    "pretax_income": {"PG": (IS_, ["^earnings before income taxes"]), "HD": (IS_, ["^earnings before provision"]), "PEP": (IS_, ["^income before income taxes"]), "CAT": (IS_, ["^consolidated profit .*before taxes"]), "LLY": (IS_, ["^income before income taxes"])},
    "income_tax_expense": {"PG": (IS_, ["^income taxes"]), "HD": (IS_, ["^provision for income taxes"]), "PEP": (IS_, ["^provision for income taxes"]), "CAT": (IS_, ["^provision \\(benefit\\) for income taxes"]), "LLY": (IS_, ["^income taxes"])},
    "net_income": {"PG": (IS_, ["^net earnings attributable to procter"]), "HD": (IS_, ["^net earnings$"]), "PEP": (IS_, ["^net income attributable to pepsico"]), "CAT": (IS_, ["^profit (\\(loss\\) )?\\d?$"]), "LLY": (IS_, ["^net income$"])},
    "eps_diluted": {"PG": (IS_, ["^diluted"]), "HD": (IS_, ["^diluted earnings per share"]), "PEP": (IS_, ["^diluted"]), "CAT": (IS_, ["^profit .*per common share . diluted"]), "LLY": (IS_, ["^diluted"])},
    "receivables_net": {"PG": (BS_, ["^accounts receivable"]), "HD": (BS_, ["^receivables, net"]), "PEP": (BS_, ["^accounts and notes receivable"]), "CAT": (BS_, ["^receivables . trade"]), "LLY": (BS_, ["^accounts receivable"])},
    "current_assets": {t: (BS_, ["^total current assets"]) for t in ("PG", "HD", "PEP", "CAT", "LLY")},
    "current_liabilities": {t: (BS_, ["^total current liabilities"]) for t in ("PG", "HD", "PEP", "CAT", "LLY")},
    "total_assets": {t: (BS_, ["^total assets"]) for t in ("PG", "HD", "PEP", "CAT", "LLY")},
    "long_term_debt": {"PG": (BS_, ["^long-term debt"]), "HD": (BS_, ["^long-term debt"]), "PEP": (BS_, ["^long-term debt"]), "CAT": (BS_, ["after:^long-term debt due after::^machinery", "after:^long-term debt due after::^financial products"]), "LLY": (BS_, ["^long-term debt"])},
    "total_liabilities": {"PG": (BS_, ["^total liabilities$"]), "HD": (BS_, ["^total liabilities$"]), "PEP": (BS_, ["^total liabilities$"]), "CAT": (BS_, ["^total liabilities$"]), "LLY": (BS_, ["^total assets", "-^total equity"])},
    "stockholders_equity": {"PG": (BS_, ["^total shareholders", "-^noncontrolling interest"]), "HD": (BS_, ["^total stockholders"]), "PEP": (BS_, ["^total pepsico common"]), "CAT": (BS_, ["^total shareholders", "-^noncontrolling interests"]), "LLY": (BS_, ["^total eli lilly|^total equity"])},
    "preferred_stock_value": {"PG": (BS_, ["^convertible class a preferred"]), "HD": None, "PEP": None, "CAT": None, "LLY": None},
    "retained_earnings": {"PG": (BS_, ["^retained earnings"]), "HD": (BS_, ["^retained earnings"]), "PEP": (BS_, ["^retained earnings"]), "CAT": (BS_, ["^profit employed"]), "LLY": (BS_, ["^retained earnings"])},
    "treasury_stock_value": {"PG": (BS_, ["^treasury stock"]), "HD": (BS_, ["^treasury stock"]), "PEP": (BS_, ["^repurchased common"]), "CAT": (BS_, ["^treasury stock"]), "LLY": None},
    "depreciation_and_amortization": {"PG": (CF_, ["^depreciation and amort"]), "HD": (CF_, ["^depreciation and amort", "?^intangible asset amort"]), "PEP": (CF_, ["^depreciation and amort"]), "CAT": (CF_, ["^depreciation and amort"]), "LLY": (CF_, ["^depreciation and amort"])},
    "operating_cash_flow": {"PG": (CF_, ["^total operating activities"]), **{t: (CF_, ["^net cash provided by.*operating"]) for t in ("HD", "PEP", "CAT", "LLY")}},
    "investing_cash_flow": {"PG": (CF_, ["^total investing activities"]), **{t: (CF_, ["^net cash .*investing"]) for t in ("HD", "PEP", "CAT", "LLY")}},
    "financing_cash_flow": {"PG": (CF_, ["^total financing activities"]), **{t: (CF_, ["^net cash .*financing"]) for t in ("HD", "PEP", "CAT", "LLY")}},
    "capex": {"PG": (CF_, ["^capital expenditures"]), "HD": (CF_, ["^capital expenditures"]), "PEP": (CF_, ["^capital spending"]), "CAT": (CF_, ["^capital expenditures"]), "LLY": (CF_, ["^purchases of property"])},
    "stock_repurchases": {"PG": (CF_, ["^treasury stock purchases"]), "HD": (CF_, ["^repurchases of common"]), "PEP": (CF_, ["^share repurchases"]), "CAT": (CF_, ["^payments to purchase|^common shares repurchased"]), "LLY": (CF_, ["^purchases of common"])},
}
# Tercera tanda: sorteadas con scripts/draw_verification_set.py ANTES de corregir las
# diferencias de la segunda. Mismas reglas: líneas elegidas leyendo los documentos.
SET3_FILINGS = [
    ("SPGI", "64040", "2022-12-31"), ("SPGI", "64040", "2025-12-31"),
    ("TXN", "97476", "2022-12-31"), ("TXN", "97476", "2025-12-31"),
    ("ORCL", "1341439", "2023-05-31"), ("ORCL", "1341439", "2026-05-31"),
    ("CSCO", "858877", "2023-07-29"), ("CSCO", "858877", "2026-07-25"),
    ("CVX", "93410", "2022-12-31"), ("CVX", "93410", "2025-12-31"),
]
SET3_MARKERS = {
    "IS": {"SPGI": ["^revenue", "^operating-related", "^diluted"], "TXN": ["^revenue", "^cost of revenue", "^diluted"], "ORCL": ["^total revenues", "^sales and marketing", "^diluted"],
           "CSCO": ["^total revenue", "^gross margin", "^diluted"], "CVX": ["^total revenues and other income", "^purchased crude", "diluted"]},
    "BS": {"SPGI": ["^total current assets", "^retained income"], "TXN": ["^total current assets", "^retained earnings"], "ORCL": ["^total current assets", "^total oracle"],
           "CSCO": ["^total current assets", "^total equity"], "CVX": ["^total current assets", "^total chevron"]},
    "CF": {"SPGI": ["^cash provided by operating", "^capital expenditures"], "TXN": ["^cash flows from operating", "^capital expenditures", "^stock repurchases"],
           "ORCL": ["^net cash provided by operating", "^capital expenditures", "^payments for repurchases"], "CSCO": ["^net cash provided by operating", "^acquisition of property"],
           "CVX": ["^net cash provided by operating", "^capital expenditures"]},
}
S3 = ("SPGI", "TXN", "ORCL", "CSCO", "CVX")
SET3_FIELDS = {
    "revenue": {"SPGI": (IS_, ["^revenue"]), "TXN": (IS_, ["^revenue"]), "ORCL": (IS_, ["^total revenues"]), "CSCO": (IS_, ["^total revenue"]), "CVX": (IS_, ["^total revenues and other income"])},
    "cost_of_revenue": {"SPGI": (IS_, ["^operating-related"]), "TXN": (IS_, ["^cost of revenue"]), "ORCL": None, "CSCO": (IS_, ["^total cost of sales"]), "CVX": None},
    "gross_profit": {"SPGI": None, "TXN": (IS_, ["^gross profit"]), "ORCL": None, "CSCO": (IS_, ["^gross margin"]), "CVX": None},
    "sga_expense": {"SPGI": (IS_, ["^selling and general"]), "TXN": (IS_, ["^selling, general"]), "ORCL": (IS_, ["^sales and marketing", "^general and admin"]), "CSCO": (IS_, ["^sales and marketing", "^general and admin"]), "CVX": (IS_, ["^selling, general"])},
    "research_and_development": {"SPGI": None, "TXN": (IS_, ["^research and dev"]), "ORCL": (IS_, ["^research and dev"]), "CSCO": (IS_, ["^research and dev"]), "CVX": None},
    "interest_expense": {"SPGI": ("NOTE", ["^interest expense$"]), "TXN": (IS_, ["^interest and debt"]), "ORCL": (IS_, ["^interest expense"]), "CSCO": (IS_, ["^interest expense"]), "CVX": (IS_, ["^interest and debt"])},
    "operating_income": {"SPGI": (IS_, ["^operating profit"]), "TXN": (IS_, ["^operating profit"]), "ORCL": (IS_, ["^operating income"]), "CSCO": (IS_, ["^operating income"]), "CVX": None},
    "pretax_income": {"SPGI": (IS_, ["^income before taxes"]), "TXN": (IS_, ["^income before income taxes"]), "ORCL": (IS_, ["^income before"]), "CSCO": (IS_, ["^income before provision"]), "CVX": (IS_, ["^income .*before income tax"])},
    "income_tax_expense": {"SPGI": (IS_, ["^provision for taxes"]), "TXN": (IS_, ["^provision for income"]), "ORCL": (IS_, ["^(provision|.?benefit|.?provision).*income taxes"]), "CSCO": (IS_, ["^provision for income"]), "CVX": (IS_, ["^income tax expense"])},
    "net_income": {"SPGI": (IS_, ["^net income attributable to s&p"]), "TXN": (IS_, ["^net income$"]), "ORCL": (IS_, ["^net income$"]), "CSCO": (IS_, ["^net income$"]), "CVX": (IS_, ["^net income .*attributable to chevron"])},
    "eps_diluted": {t: (IS_, ["diluted"]) for t in S3},
    "receivables_net": {"SPGI": (BS_, ["^accounts receivable"]), "TXN": (BS_, ["^accounts receivable"]), "ORCL": (BS_, ["^trade receivables"]), "CSCO": (BS_, ["^accounts receivable"]), "CVX": (BS_, ["^accounts and notes receivable"])},
    "current_assets": {t: (BS_, ["^total current assets"]) for t in S3},
    "current_liabilities": {t: (BS_, ["^total current liabilities"]) for t in S3},
    "total_assets": {t: (BS_, ["^total assets"]) for t in S3},
    "long_term_debt": {**{t: (BS_, ["^long-term debt"]) for t in S3}, "ORCL": (BS_, ["^notes payable and other borrowings, non"])},
    "total_liabilities": {**{t: (BS_, ["^total liabilities( \\d)?$"]) for t in S3}, "ORCL": (BS_, ["^total assets", "-^total (stockholders. )?equity"])},
    "stockholders_equity": {"SPGI": (BS_, ["^total equity . controlling"]), "TXN": (BS_, ["^total stockholders"]), "ORCL": (BS_, ["^total oracle"]), "CSCO": (BS_, ["^total equity"]), "CVX": (BS_, ["^total chevron"])},
    "preferred_stock_value": {"SPGI": None, "TXN": (BS_, ["^preferred stock"]), "ORCL": (BS_, ["^preferred stock"]), "CSCO": (BS_, ["^preferred stock"]), "CVX": (BS_, ["^preferred stock"])},
    "retained_earnings": {"SPGI": (BS_, ["^retained income"]), "TXN": (BS_, ["^retained earnings"]), "ORCL": (BS_, ["^accumulated deficit"]), "CSCO": (BS_, ["^retained earnings|accumulated deficit"]), "CVX": (BS_, ["^retained earnings"])},
    "treasury_stock_value": {"SPGI": (BS_, ["common stock in treasury"]), "TXN": (BS_, ["after:^treasury common stock::^shares"]), "ORCL": None, "CSCO": None, "CVX": (BS_, ["^treasury stock"])},
    "depreciation_and_amortization": {"SPGI": (CF_, ["^depreciation$", "^amortization of intangibles"]), "TXN": (CF_, ["^depreciation$", "?^amortization of acquisition", "?^amortization of capitalized software"]), "ORCL": (CF_, ["^depreciation$", "^amortization of intangible"]), "CSCO": (CF_, ["^depreciation, amortization"]), "CVX": (CF_, ["^depreciation, depletion"])},
    "operating_cash_flow": {**{t: (CF_, ["^net cash provided by operating"]) for t in S3}, "SPGI": (CF_, ["^cash provided by operating"]), "TXN": (CF_, ["^cash flows from operating"])},
    "investing_cash_flow": {t: (CF_, ["^(net )?cash .*investing"]) for t in S3},
    "financing_cash_flow": {t: (CF_, ["^(net )?cash .*financing"]) for t in S3},
    "capex": {**{t: (CF_, ["^capital expenditures"]) for t in S3}, "CSCO": (CF_, ["^acquisition of property"])},
    "stock_repurchases": {"SPGI": (CF_, ["^repurchase of treasury"]), "TXN": (CF_, ["^stock repurchases"]), "ORCL": (CF_, ["^payments for repurchases"]), "CSCO": (CF_, ["^repurchases of common"]), "CVX": (CF_, ["^net .*treasury shares"])},
}
SETS = {
    "used": {"filings": FILINGS, "markers": TABLE_MARKERS, "fields": F, "csv": "10k_verification.csv", "md": "phase8a_10k_verification.md",
             "title": "Phase 8a — engine vs. 10-K documents (companies used to fix the engine)"},
    "new": {"filings": NEW_FILINGS, "markers": NEW_MARKERS, "fields": NEW_FIELDS, "csv": "10k_verification_new.csv", "md": "phase8a_10k_verification_new.md",
            "title": "Phase 8a — engine vs. 10-K documents (companies not used to fix the engine)"},
}
SETS["set3"] = {"filings": SET3_FILINGS, "markers": SET3_MARKERS, "fields": SET3_FIELDS, "csv": "10k_verification_set3.csv", "md": "phase8a_10k_verification_set3.md",
                "title": "Phase 8a — engine vs. 10-K documents (third set, drawn by seed before the fixes)"}
_ALL4 = ("FIVE", "ABT", "AMD", "DIS", "SBUX")
SET4_FILINGS = [
    ("FIVE", "1177609", "2023-01-28"), ("FIVE", "1177609", "2026-01-31"),
    ("ABT", "1800", "2022-12-31"), ("ABT", "1800", "2025-12-31"),
    ("AMD", "2488", "2022-12-31"), ("AMD", "2488", "2025-12-27"),
    ("DIS", "1744489", "2023-09-30"), ("DIS", "1744489", "2026-10-03"),
    ("SBUX", "829224", "2023-10-01"), ("SBUX", "829224", "2026-09-27"),
]
SET4_MARKERS = {
    "IS": {"FIVE": ["^net sales", "^cost of goods sold", "^basic income per common share$"], "ABT": ["^net sales", "^operating earnings", "^diluted"],
           "AMD": ["^net revenue", "^total cost of sales", "diluted"], "DIS": ["^total revenues", "^net income attributable to the walt disney"],
           "SBUX": ["^total net revenues", "^product and distribution", "^earnings per share . diluted"]},
    "BS": {"FIVE": ["^total current assets", "^additional paid-in"], "ABT": ["^total current assets", "^trade receivables"],
           "AMD": ["^total current assets", "^total stockholders"], "DIS": ["^total current assets", "^total disney shareholders"],
           "SBUX": ["^total current assets", "^total deficit"]},
    "CF": {"FIVE": ["^net cash provided by operating", "^capital expenditures"], "ABT": ["^net cash from operating", "^acquisitions of property"],
           "AMD": ["^net cash provided by operating", "^purchases of property"], "DIS": ["^cash provided by operations", "^investments in parks"],
           "SBUX": ["^net cash provided by.*operating", "^additions to property"]},
}
SET4_FIELDS = {
    "revenue": {"FIVE": (IS_, ["^net sales"]), "ABT": (IS_, ["^net sales"]), "AMD": (IS_, ["^net revenue"]), "DIS": (IS_, ["^total revenues"]), "SBUX": (IS_, ["^total net revenues"])},
    "cost_of_revenue": {"FIVE": (IS_, ["^cost of goods sold"]), "ABT": (IS_, ["^cost of products sold"]), "AMD": (IS_, ["^total cost of sales"]),
                        "DIS": (IS_, ["-^cost of services", "-^cost of products"]), "SBUX": (IS_, ["^product and distribution"])},
    "gross_profit": {"FIVE@2023-01-28": (IS_, ["^gross profit"]), "FIVE": (IS_, ["^net sales", "-^cost of goods sold"]), "ABT": (IS_, ["^net sales", "-^cost of products sold"]),
                     "AMD": (IS_, ["^gross profit"]), "DIS": (IS_, ["^total revenues", "^cost of services", "^cost of products"]), "SBUX": (IS_, ["^total net revenues", "-^product and distribution"])},
    "sga_expense": {"FIVE": (IS_, ["^selling, general"]), "ABT": (IS_, ["^selling, general"]), "AMD": (IS_, ["^marketing, general"]), "DIS": (IS_, ["-^selling, general"]), "SBUX": None},
    "research_and_development": {"FIVE": None, "ABT": (IS_, ["^research and dev"]), "AMD": (IS_, ["^research and dev"]), "DIS": None, "SBUX": None},
    "interest_expense": {"FIVE": None, "ABT": (IS_, ["^interest expense"]), "AMD": (IS_, ["^interest expense"]), "DIS": ("NOTE", ["^interest expense$"]), "SBUX": (IS_, ["^interest expense"])},
    "operating_income": {"FIVE": (IS_, ["^operating income"]), "ABT": (IS_, ["^operating earnings"]), "AMD": (IS_, ["^operating income"]), "DIS": None, "SBUX": (IS_, ["^operating income"])},
    "pretax_income": {"FIVE": (IS_, ["^income before income taxes"]), "ABT": (IS_, ["^earnings .*before tax"]), "AMD": (IS_, ["^income .*before income taxes"]),
                      "DIS": (IS_, ["^income .*before income taxes"]), "SBUX": (IS_, ["^earnings before income taxes"])},
    "income_tax_expense": {"FIVE": (IS_, ["^income tax expense"]), "ABT": (IS_, ["^taxes on earnings"]), "AMD": (IS_, ["^income tax provision"]), "DIS": (IS_, ["-^income taxes"]), "SBUX": (IS_, ["^income tax expense"])},
    "net_income": {"FIVE": (IS_, ["^net income$"]), "ABT": (IS_, ["^net earnings$"]), "AMD": (IS_, ["^net income$"]), "DIS": (IS_, ["^net income attributable to the walt"]), "SBUX": (IS_, ["^net earnings attributable to starbucks"])},
    "eps_diluted": {"FIVE": (IS_, ["^diluted income per"]), "ABT@2022-12-31": (IS_, ["after:^diluted earnings per::^net earnings$"]), "ABT": (IS_, ["^diluted earnings per"]), "AMD": (IS_, ["^diluted( earnings per share)?$"]),
                    "DIS": ("NOTE", ["^diluted earnings per share attributable"]), "SBUX": (IS_, ["^earnings per share . diluted"])},
    "receivables_net": {"FIVE": None, "ABT": (BS_, ["^trade receivables"]), "AMD": (BS_, ["^accounts receivable"]), "DIS": (BS_, ["^receivables, net"]), "SBUX": (BS_, ["^accounts receivable"])},
    "current_assets": {t: (BS_, ["^total current assets"]) for t in _ALL4},
    "current_liabilities": {t: (BS_, ["^total current liabilities"]) for t in _ALL4},
    "total_assets": {**{t: (BS_, ["^total assets"]) for t in _ALL4}, "FIVE": (BS_, ["after:^other assets::unlabeled"]), "ABT": (BS_, ["after:^deferred income taxes and other::unlabeled"])},
    "long_term_debt": {"FIVE": None, "ABT": (BS_, ["^long-term debt"]), "AMD": (BS_, ["^long-term debt, net of current"]), "DIS": (BS_, ["^borrowings"]), "SBUX": (BS_, ["^long-term debt"])},
    "total_liabilities": {"FIVE": (BS_, ["^total liabilities"]), "ABT": (BS_, ["after:^deferred income taxes and other::unlabeled", "-^total shareholders. investment"]),
                          "AMD": (BS_, ["^total assets", "-^total stockholders"]), "DIS": (BS_, ["^total assets", "-^total equity", "-^redeemable noncontrolling"]), "SBUX": (BS_, ["^total liabilities$"])},
    "stockholders_equity": {"FIVE": (BS_, ["^total shareholders"]), "ABT": (BS_, ["^total abbott"]), "AMD": (BS_, ["^total stockholders"]), "DIS": (BS_, ["^total disney"]), "SBUX": (BS_, ["^total shareholders. deficit"])},
    "preferred_stock_value": {"FIVE": ("ZERO", "no preferred line; authorized, none outstanding"), "ABT": (BS_, ["^preferred shares"]), "AMD": ("ZERO", "no preferred stock in the balance sheet or equity statement"),
                              "DIS": (BS_, ["^preferred stock"]), "SBUX": ("ZERO", "equity note: none of the authorized preferred was outstanding")},
    "retained_earnings": {"FIVE": (BS_, ["^retained earnings"]), "ABT": (BS_, ["^earnings employed"]), "AMD": (BS_, ["^retained earnings|^accumulated deficit"]), "DIS": (BS_, ["^retained earnings"]), "SBUX": (BS_, ["^retained deficit"])},
    "treasury_stock_value": {"FIVE": None, "ABT": (BS_, ["^common shares held in treasury"]), "AMD": (BS_, ["^treasury stock"]), "DIS": (BS_, ["^treasury stock"]), "SBUX": None},
    "depreciation_and_amortization": {**{t: (CF_, ["^depreciation and amortization"]) for t in _ALL4}, "ABT": (CF_, ["^depreciation$", "^amortization of intangible"]),
                                      "AMD": (CF_, ["^depreciation and amortization", "?^amortization of acquisition-related"])},
    "operating_cash_flow": {"FIVE": (CF_, ["^net cash provided by operating"]), "ABT": (CF_, ["^net cash from operating"]), "AMD": (CF_, ["^net cash provided by operating activities$"]),
                            "DIS": (CF_, ["^cash provided by operations( - continuing operations)?$", "?^cash provided by operations - discontinued"]), "SBUX": (CF_, ["^net cash provided by.*operating"])},
    "investing_cash_flow": {"FIVE": (CF_, ["^net cash .*investing"]), "ABT": (CF_, ["^net cash .*investing"]), "AMD": (CF_, ["^net cash .*investing activities$"]),
                            "DIS": (CF_, ["^cash .*investing activities( - continuing operations)?$", "?^cash .*investing activities - discontinued"]), "SBUX": (CF_, ["^net cash .*investing"])},
    "financing_cash_flow": {"FIVE": (CF_, ["^net cash .*financing"]), "ABT": (CF_, ["^net cash .*financing"]), "AMD": (CF_, ["^net cash .*financing activities$"]),
                            "DIS": (CF_, ["^cash .*financing activities( - continuing operations)?$", "?^cash .*financing activities - discontinued"]), "SBUX": (CF_, ["^net cash .*financing"])},
    "capex": {"FIVE": (CF_, ["^capital expenditures"]), "ABT": (CF_, ["^acquisitions of property"]), "AMD": (CF_, ["^purchases of property"]), "DIS": (CF_, ["^investments in parks"]), "SBUX": (CF_, ["^additions to property"])},
    "stock_repurchases": {"FIVE": (CF_, ["^repurchase and retirement"]), "ABT": (CF_, ["^purchases of common shares"]), "AMD": (CF_, ["^repurchases of common stock"]),
                          "DIS@2023-09-30": None, "DIS": (CF_, ["^repurchases of common stock"]), "SBUX": (CF_, ["^repurchase of common stock"])},
}
SETS["set4"] = {"filings": SET4_FILINGS, "markers": SET4_MARKERS, "fields": SET4_FIELDS, "scale": {"FIVE": 1e3}, "csv": "10k_verification_set4.csv", "md": "phase8a_10k_verification_set4.md",
                "title": "Phase 8a — engine vs. 10-K documents (fourth set, drawn by seed and pre-registered)"}
ABSOLUTE = {"interest_expense", "preferred_stock_value", "capex", "stock_repurchases", "treasury_stock_value"}


def parse_number(text: str) -> float | None:
    if text.strip() in ("—", "–", "-"):
        return 0.0
    m = re.fullmatch(r"\$?\s*(\(?)\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*\)?", text.replace("\xa0", " ").strip())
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
                if parse_number(cells[0]) is not None and not re.fullmatch(r"(19|20)\d\d", cells[0]):
                    cells = ["(unlabeled)", *cells]  # total sin rótulo (ej. total de activos de ABT y FIVE)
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
                if any(l.startswith("total current assets") for l in labels) and not any(l.startswith("total current liabilities") for l in labels):
                    return rows + tables[index + 1]  # balance partido en dos tablas (ABT)
                return rows + [r for t in tables[index + 1 : index + 4] for r in t] if split else rows
    return None


def statement_value(rows, patterns: list[str], year_columns: int):
    """Prefijos: "-" resta; "?" opcional; "after:ENCABEZADO::rótulo" = primera
    coincidencia después de ese encabezado."""
    total, used = 0.0, []
    for pattern in patterns:
        sign = -1 if pattern.startswith("-") else 1
        optional = pattern.startswith("?") or (sign < 0 and "redeemable" in pattern)
        regex = pattern.lstrip("-?")
        candidates = rows
        if regex.startswith("after:"):
            heading, regex = regex[len("after:"):].split("::")
            start = next((i for i, (l, _) in enumerate(rows) if re.search(heading, l.lower())), None)
            candidates = rows[start:] if start is not None else []
        match = next(((l, v) for l, v in candidates if re.search(regex, l.lower()) and v), None)
        if match is None:
            if optional:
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


def evaluate(which: str, client: EdgarClient, read_only: bool = False) -> pd.DataFrame:
    """`read_only`: solo el lado 10-K, sin calcular ni mostrar nada del motor."""
    cfg = SETS[which]
    CACHE.mkdir(parents=True, exist_ok=True)
    tag_map, out = load_tag_map(), []
    for ticker, cik, report_date in cfg["filings"]:
        filing = locate(client, cik, report_date)
        path = CACHE / f"{ticker}_{report_date}.htm"
        download(client, filing["url"], path)
        tables = read_tables(path)
        statements = {k: find_statement(tables, cfg["markers"][k][ticker], n) for k, (_, n) in STATEMENTS.items()}
        scale = cfg.get("scale", {}).get(ticker, 1e6)
        fy = fiscal_year_of(report_date)
        if not read_only:
            facts = client.get_company_facts(ticker)
            table = build_annual_table(facts, tag_map, as_of=filing["filed"])
            today = build_annual_table(facts, tag_map)
        for field, specs in cfg["fields"].items():
            spec = specs.get(f"{ticker}@{report_date}", specs[ticker])
            engine, tag = None, "—"
            if not read_only:
                engine = table[field].get(fy) if field in table.columns else None
                engine = None if engine is None or pd.isna(engine) else float(engine)
                rows = annual_rows(facts, field, tag_map, as_of=filing["filed"])
                tag = rows.loc[rows["fiscal_year"] == fy, "tag"].iloc[0] if not rows.empty and (rows["fiscal_year"] == fy).any() else ("derived" if engine is not None else "—")
            row = {"ticker": ticker, "fiscal_year": fy, "period_end": report_date, "filed": filing["filed"], "field": field,
                   "section": "", "line_in_10k": "", "value_10k": None, "value_engine": engine, "engine_tag": tag, "url": filing["url"]}
            eps = field == "eps_diluted"
            # redondeo del propio 10-K: EPS a centavos; miles en FIVE; 0.1 millones o más fino en el resto
            unit = 0.005 if eps else (0.051e6 if scale == 1e6 else 0.51 * scale)
            value = None
            if spec is None:
                row["line_in_10k"] = "line not presented in the statement"
                row["status"] = "OK (absent in both)" if engine is None else ("DERIVED (no 10-K line)" if tag == "derived" else "ENGINE VALUE, NO 10-K LINE")
            elif spec[0] == "ZERO":
                value, row["section"], row["line_in_10k"] = 0.0, "Equity section / equity note", spec[1]
            elif spec[0] == "NOTE":
                found = next(((l, v) for rows in tables for l, v in rows if re.search(spec[1][0], l.lower()) and v), None)
                row["section"] = "Table in the notes / MD&A (not on the face of the statements)"
                row["line_in_10k"] = f"{found[0]} = {found[1][0]:g}" if found else "no row found"
                if found is None:
                    row["status"] = "NOT READ"
                else:
                    value = found[1][0] * (1.0 if eps else scale)
                    value = abs(value) if field in ABSOLUTE else value
            else:
                name, n = STATEMENTS[spec[0]]
                row["section"] = f"Item 8, {name}"
                if statements[spec[0]] is None:
                    row["status"], row["line_in_10k"] = "NOT READ", "statement table not found"
                else:
                    raw, row["line_in_10k"] = statement_value(statements[spec[0]], spec[1], n)
                    if raw is None:
                        row["status"] = "NOT READ"
                    else:
                        value = (abs(raw) if field in ABSOLUTE else raw) * (1.0 if eps else scale)
            if value is not None:
                row["value_10k"] = value
                row["status"] = "ENGINE MISSING" if engine is None else ("MATCH" if abs(engine - value) <= unit else "MISMATCH")
            if read_only:
                row["status"] = "READ" if value is not None else row["status"].replace("OK (absent in both)", "no line")
            elif row["status"] == "ENGINE MISSING" and field in today.columns and pd.notna(today[field].get(fy)):
                if abs(today[field].get(fy) - value) <= unit:
                    row["status"] = "MISSING AT FILING DATE, MATCHES TODAY"
            out.append(row)
    return pd.DataFrame(out)


def main(which: str, suffix: str = "") -> None:
    cfg = SETS[which]
    out_csv = ROOT / "results" / "phase8a" / cfg["csv"].replace(".csv", f"{suffix}.csv")
    out_md = ROOT / "docs" / cfg["md"].replace(".md", f"{suffix}.md")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = evaluate(which, EdgarClient())
    df.to_csv(out_csv, index=False)
    print(df["status"].value_counts().to_string())
    render(df, cfg["title"], out_md, f"python -m scripts.verify_10k {which} {suffix}".strip())


def fmt(x, field) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:.2f}" if field == "eps_diluted" else f"{x / 1e6:,.1f}"


def render(df: pd.DataFrame, title: str, out_md: Path, command: str) -> None:
    lines = [f"# {title}", "",
             f"Generated by `{command}`; do not edit by hand. Values in USD millions (EPS in USD).",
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
    out_md.write_text("\n".join(lines), encoding="utf-8")


def read_only(which: str) -> None:
    """Imprime solo el lado 10-K, sin valores del motor."""
    df = evaluate(which, EdgarClient(), read_only=True)
    for (ticker, end), g in df.groupby(["ticker", "period_end"], sort=False):
        print(f"## {ticker} {end}")
        for r in g.itertuples():
            print(f"  {r.status:9} {r.field:30} {fmt(r.value_10k, r.field):>14}  {r.line_in_10k[:110]}")


if __name__ == "__main__" and sys.argv[1] == "read":
    read_only(sys.argv[2])
elif __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
