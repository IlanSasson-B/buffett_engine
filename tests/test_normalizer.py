"""Tests de src/normalizer.py contra companyfacts REALES (tests/fixtures/*.json).

La evidencia contra los documentos 10-K está en docs/phase8a_10k_verification.md.
Si la SEC reexpresa un año o cambia de tag, estos tests fallan a propósito.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.normalizer import build_annual_table, compute_ttm, extract_metric, load_tag_map

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TICKERS = ["KO", "MSFT", "AAPL", "MCO", "WMT"]


def _load_fixture(ticker: str) -> dict:
    path = FIXTURES_DIR / f"{ticker}.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} no existe. Corre: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def tag_map():
    return load_tag_map()


@pytest.fixture(scope="module", params=TICKERS)
def company_table(request, tag_map):
    facts = _load_fixture(request.param)
    return request.param, build_annual_table(facts, tag_map)


# Valores de regresión. KO 2021-2023 y WMT 2023 están en los 10-K leídos por
# scripts/verify_10k.py (docs/phase8a_10k_verification.md); los demás NO están
# verificados contra el documento.
EXPECTED_REVENUE = {
    ("KO", 2019): 37_266_000_000,
    ("KO", 2020): 33_014_000_000,
    ("KO", 2021): 38_655_000_000,
    ("KO", 2022): 43_004_000_000,
    ("AAPL", 2023): 383_285_000_000,
    ("AAPL", 2024): 391_035_000_000,
    ("MSFT", 2023): 211_915_000_000,
    ("MSFT", 2024): 245_122_000_000,
    ("MCO", 2022): 5_468_000_000,
    ("WMT", 2023): 611_289_000_000,
}

EXPECTED_EPS_DILUTED = {
    ("AAPL", 2023): 6.13,
    ("AAPL", 2024): 6.08,
    ("MSFT", 2024): 11.80,
}


def test_annual_table_has_rows_for_all_companies(company_table):
    ticker, table = company_table
    assert len(table) >= 4, f"{ticker}: se esperaban al menos 4 años de 10-K"


def test_revenue_matches_known_10k_figures(company_table):
    ticker, table = company_table
    for (t, year), expected in EXPECTED_REVENUE.items():
        if t != ticker:
            continue
        assert year in table.index, f"{ticker}: falta el año fiscal {year}"
        actual = table.loc[year, "revenue"]
        assert actual == expected, f"{ticker} {year}: revenue {actual} != esperado {expected}"


def test_diluted_eps_matches_known_10k_figures(company_table):
    ticker, table = company_table
    for (t, year), expected in EXPECTED_EPS_DILUTED.items():
        if t != ticker:
            continue
        actual = table.loc[year, "eps_diluted"]
        assert actual == pytest.approx(expected, abs=0.01), (
            f"{ticker} {year}: eps_diluted {actual} != esperado {expected}"
        )


def test_gross_profit_margin_is_sane_for_each_company(company_table):
    ticker, table = company_table
    margins = (table["gross_profit"] / table["revenue"]).dropna()
    assert not margins.empty
    # ningún margen bruto debería salir negativo ni mayor a 100% por un error de mapeo
    assert (margins > 0).all()
    assert (margins < 1).all()


def test_gross_profit_is_derived_when_tag_missing():
    # KO sí reporta GrossProfit directo; forzamos la derivación quitando ese tag
    # del mapa para probar el fallback revenue - cost_of_revenue.
    facts = _load_fixture("KO")
    tag_map = load_tag_map()
    tag_map["gross_profit"] = {"tags": [], "derive_if_missing": "revenue - cost_of_revenue"}
    table = build_annual_table(facts, tag_map)
    assert "gross_profit" in table.columns
    assert table["gross_profit"].notna().any()


def test_extract_metric_dedupes_restated_values():
    facts = _load_fixture("KO")
    tag_map = load_tag_map()
    df = extract_metric(facts, "revenue", tag_map)
    # no debe haber dos filas para el mismo periodo (start, end)
    duplicated = df.duplicated(subset=["start", "end"])
    assert not duplicated.any()


def test_compute_ttm_sums_last_four_quarters():
    import pandas as pd

    quarterly = pd.DataFrame(
        {
            "end": ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"],
            "val": [10, 20, 30, 40, 15],
        }
    )
    ttm = compute_ttm(quarterly)
    # último TTM = Q2'23+Q3'23+Q4'23+Q1'24 = 20+30+40+15
    assert ttm.iloc[-1] == 105
    # primeros 3 periodos no tienen suficientes trimestres previos
    assert ttm.iloc[:3].isna().all()


# --- original filing events (Target B entry dates) ---------------------------

from src.normalizer import get_original_filing_events


def _facts_with(observations):
    return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": observations}}}}}


def test_filing_events_keep_earliest_filed_per_period():
    facts = _facts_with([
        {"form": "10-K", "start": "2022-01-01", "end": "2022-12-31", "filed": "2023-02-20", "val": 1},
        {"form": "10-K", "start": "2022-01-01", "end": "2022-12-31", "filed": "2024-02-20", "val": 1},
    ])
    events = get_original_filing_events(facts, forms=("10-K",))
    assert list(events["filed"]) == ["2023-02-20"]


def test_filing_events_drop_untimely_first_appearances():
    # periodo visto por primera vez como comparativo dos años después
    facts = _facts_with([
        {"form": "10-K", "start": "2008-01-01", "end": "2008-12-31", "filed": "2010-02-20", "val": 1},
        {"form": "10-K", "start": "2009-01-01", "end": "2009-12-31", "filed": "2010-02-20", "val": 1},
    ])
    events = get_original_filing_events(facts, forms=("10-K",))
    assert list(events["period_end"]) == ["2009-12-31"]


def test_filing_events_respect_form_filter():
    facts = _facts_with([
        {"form": "10-Q", "start": "2023-01-01", "end": "2023-03-31", "filed": "2023-04-28", "val": 1},
        {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-02-20", "val": 1},
    ])
    assert len(get_original_filing_events(facts, forms=("10-K",))) == 1
    assert len(get_original_filing_events(facts, forms=("10-K", "10-Q"))) == 2


# --- regresiones Fase 8a ------------------------------------------------------

from src.normalizer import annual_rows, extract_quarterly_metric, fiscal_year_of


def _obs(val, filed, start="2023-01-01", end="2023-12-31", form="10-K"):
    return {"form": form, "start": start, "end": end, "filed": filed, "val": val}


def _facts(**tags):
    return {"facts": {"us-gaap": {t: {"units": {"USD": o}} for t, o in tags.items()}}}


def test_tag_priority_beats_later_filing():
    facts = _facts(NetIncomeLoss=[_obs(100, "2024-02-01")], ProfitLoss=[_obs(110, "2026-02-01")])
    assert annual_rows(facts, "net_income", load_tag_map())["val"].tolist() == [100]


def test_lower_priority_tag_still_fills_missing_periods():
    facts = _facts(NetIncomeLoss=[_obs(100, "2024-02-01")],
                   ProfitLoss=[_obs(90, "2023-02-01", "2022-01-01", "2022-12-31")])
    assert build_annual_table(facts)["net_income"].to_dict() == {2022: 90, 2023: 100}


def test_q4_never_mixes_tags():
    facts = _facts(
        NetIncomeLoss=[_obs(100, "2024-02-01")],
        ProfitLoss=[_obs(80, "2023-11-01", "2023-01-01", "2023-09-30", "10-Q")],
    )
    assert extract_quarterly_metric(facts, "net_income", load_tag_map()).empty


def test_wmt_quarters_exclude_noncontrolling_interest():
    q = extract_quarterly_metric(_load_fixture("WMT"), "net_income", load_tag_map()).set_index("end")["val"]
    assert q["2023-04-30"] == 1_673_000_000  # no 1,896 (consolidado con minoritarios)


def test_january_close_belongs_to_previous_year_without_collision():
    assert fiscal_year_of("2023-01-01") == 2022
    assert fiscal_year_of("2023-12-31") == 2023
    assert fiscal_year_of("2024-01-31") == 2024
    facts = _facts(NetIncomeLoss=[_obs(1, "2023-02-01", "2022-01-03", "2023-01-01"), _obs(2, "2024-02-01", "2023-01-02")])
    assert annual_rows(facts, "net_income", load_tag_map())["fiscal_year"].tolist() == [2022, 2023]


def test_quarter_with_shifted_close_is_not_counted_twice():
    facts = _facts(NetIncomeLoss=[
        _obs(5, "2015-06-01", "2015-02-01", "2015-05-02", "10-Q"), _obs(5, "2016-06-01", "2015-02-02", "2015-05-03", "10-Q")])
    assert len(extract_quarterly_metric(facts, "net_income", load_tag_map())) == 1


def _instant(val, end="2023-12-31", filed="2024-02-01"):
    return {"form": "10-K", "end": end, "filed": filed, "val": val}


def test_derived_liabilities_subtract_all_noncontrolling_interests():
    facts = _facts(Assets=[_instant(252399)], StockholdersEquity=[_instant(83861)],
                   StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=[_instant(90349)],
                   RedeemableNoncontrollingInterestEquityCarryingAmount=[_instant(222)])
    assert build_annual_table(facts).loc[2023, "total_liabilities"] == 161828


def test_derivation_is_per_row_not_per_column():
    facts = _facts(Assets=[_instant(100), _instant(90, "2022-12-31")], Liabilities=[_instant(60)],
                   StockholdersEquity=[_instant(40), _instant(35, "2022-12-31")])
    assert build_annual_table(facts)["total_liabilities"].to_dict() == {2022: 55, 2023: 60}


def test_sga_is_the_sum_when_reported_in_two_lines():
    facts = _facts(GeneralAndAdministrativeExpense=[_obs(3000, "2024-02-01")], SellingAndMarketingExpense=[_obs(14345, "2024-02-01")])
    assert build_annual_table(facts).loc[2023, "sga_expense"] == 17345


def test_sga_is_unknown_when_only_one_half_is_reported():
    facts = _facts(GeneralAndAdministrativeExpense=[_obs(3000, "2024-02-01")])
    table = build_annual_table(facts)
    assert "sga_expense" not in table.columns or table["sga_expense"].isna().all()


def test_gross_interest_is_derived_from_net_before_falling_back_to_debt_only():
    # WMT FY2024 (10-K): deuda 2,259 + arrendamientos 424 = 2,683; ingreso 546; neto -2,137
    facts = _facts(InterestExpenseDebt=[_obs(2259, "2024-03-15")], InvestmentIncomeInterest=[_obs(546, "2024-03-15")],
                   InterestIncomeExpenseNonoperatingNet=[_obs(-2137, "2024-03-15")])
    assert build_annual_table(facts).loc[2023, "interest_expense"] == 2683
    assert build_annual_table(_facts(InterestExpenseDebt=[_obs(2259, "2024-03-15")])).loc[2023, "interest_expense"] == 2259


def test_net_income_excludes_noncontrolling_interest_when_derived():
    # CAT FY2025: consolidada 8,882, minoritarios -2, utilidad 8,884
    facts = _facts(ProfitLoss=[_obs(8882, "2024-02-01")], NetIncomeLossAttributableToNoncontrollingInterest=[_obs(-2, "2024-02-01")])
    assert build_annual_table(facts).loc[2023, "net_income"] == 8884


def test_equity_excludes_noncontrolling_interest_when_derived():
    # PG FY2026: total 54,311, minoritarios 230
    incl = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    facts = _facts(Assets=[_instant(126521)], MinorityInterest=[_instant(230)], **{incl: [_instant(54311)]})
    assert build_annual_table(facts).loc[2023, "stockholders_equity"] == 54081
    facts = _facts(Assets=[_instant(126521)], **{incl: [_instant(54311)]})
    assert build_annual_table(facts).loc[2023, "stockholders_equity"] == 54311


def test_balance_seen_only_in_the_next_10q_fills_the_fiscal_close():
    q = {"form": "10-Q", "end": "2023-12-31", "filed": "2024-04-20", "val": 756}
    other = {"form": "10-Q", "end": "2024-03-31", "filed": "2024-04-20", "val": 750}
    facts = _facts(Assets=[_instant(100)], PreferredStockValue=[q, other])
    assert build_annual_table(facts)["preferred_stock_value"].to_dict() == {2023: 756}
    assert "preferred_stock_value" not in build_annual_table(facts, as_of="2024-02-15").columns  # aún no era público


def test_pep_net_interest_is_not_taken_as_gross():
    facts = _facts(InterestExpense=[_obs(1121, "2024-02-01")])
    assert "interest_expense" in build_annual_table(facts).columns
    assert "interest_expense" not in build_annual_table({**facts, "cik": 77476}).columns


def test_hd_amortization_is_added_only_from_the_filing_that_splits_it():
    facts = _facts(
        DepreciationDepletionAndAmortization=[_obs(3514, "2026-03-18"), _obs(2975, "2023-03-15", "2022-01-01", "2022-12-31")],
        AmortizationOfIntangibleAssets=[_obs(607, "2026-03-18"), _obs(179, "2023-03-15", "2022-01-01", "2022-12-31")],
    )
    table = build_annual_table({**facts, "cik": 354950})["depreciation_and_amortization"]
    assert table.to_dict() == {2022: 2975, 2023: 4121}


def test_filing_events_accept_companies_without_net_income_tag():
    facts = _facts(ProfitLoss=[_obs(1, "2024-02-20")])
    assert get_original_filing_events(facts)["filed"].tolist() == ["2024-02-20"]


def test_net_income_available_to_common_is_the_last_resort():
    # TGT y ABBV en años en que solo existe esta etiqueta
    only = _facts(NetIncomeLossAvailableToCommonStockholdersBasic=[_obs(2488, "2024-02-01")])
    assert build_annual_table(only).loc[2023, "net_income"] == 2488
    # AVGO: descuenta dividendos preferentes; la utilidad consolidada tiene prioridad
    both = _facts(NetIncomeLossAvailableToCommonStockholdersBasic=[_obs(2663, "2024-02-01")], ProfitLoss=[_obs(2960, "2024-02-01")])
    assert build_annual_table(both).loc[2023, "net_income"] == 2960


# --- Última ronda 8a: reglas generales de depreciación e intereses -------------

def _da(facts):
    table = build_annual_table(facts)
    return table["depreciation_and_amortization"].get(2023) if "depreciation_and_amortization" in table.columns else None


def _missing(value):
    return value is None or value != value


def test_depreciation_uses_the_largest_total_tag():
    facts = _facts(DepreciationDepletionAndAmortization=[_obs(457, "2025-02-01")], DepreciationAndAmortization=[_obs(2097, "2024-02-01")])
    assert _da(facts) == 2097


def test_depreciation_max_compares_latest_version_of_each_tag():
    facts = _facts(DepreciationAndAmortization=[_obs(500, "2024-02-01"), _obs(400, "2025-02-01")])
    assert _da(facts) == 400  # reexpresión a la baja: manda la última versión del mismo tag


def test_depreciation_total_smaller_than_its_component_is_unknown():
    # CSCO FY2026: "total" 700 < amortización de intangibles 916 (10-K: 2,540)
    facts = _facts(DepreciationDepletionAndAmortization=[_obs(700, "2024-02-01")], AmortizationOfIntangibleAssets=[_obs(916, "2024-02-01")])
    assert _missing(_da(facts))


def test_depreciation_is_summed_from_its_components():
    # TXN FY2025: 1,918 + 81; ORCL FY2026: 7,623 + 1,671
    assert _da(_facts(Depreciation=[_obs(1918, "2024-02-01")], CapitalizedComputerSoftwareAmortization1=[_obs(81, "2024-02-01")])) == 1999
    assert _da(_facts(Depreciation=[_obs(7623, "2024-02-01")], AmortizationOfIntangibleAssets=[_obs(1671, "2024-02-01")])) == 9294


def test_depreciation_alone_is_not_the_total():
    assert _missing(_da(_facts(Depreciation=[_obs(1918, "2024-02-01")])))


def test_interest_equal_to_net_is_unknown_only_with_interest_income():
    net = dict(InterestExpense=[_obs(100, "2024-02-01")], InterestIncomeExpenseNet=[_obs(-100, "2024-02-01")])
    with_income = build_annual_table(_facts(**net, InvestmentIncomeInterest=[_obs(30, "2024-02-01")]))
    assert _missing(with_income["interest_expense"].get(2023))
    zero = build_annual_table(_facts(**net, InvestmentIncomeInterest=[_obs(0, "2024-02-01")]))
    assert zero.loc[2023, "interest_expense"] == 100
    assert build_annual_table(_facts(**net)).loc[2023, "interest_expense"] == 100


def test_gross_interest_with_income_and_different_net_is_kept():
    facts = _facts(InterestExpense=[_obs(130, "2024-02-01")], InterestIncomeExpenseNet=[_obs(-100, "2024-02-01")],
                   InvestmentIncomeInterest=[_obs(30, "2024-02-01")])
    assert build_annual_table(facts).loc[2023, "interest_expense"] == 130
