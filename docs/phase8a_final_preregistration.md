# Phase 8a — last Layer 1 round: pre-registration

Committed before the engine is changed, before the new 10-Ks are opened and before the new companies' engine output is looked at.
Criterion set by the user: wrong values ≤ 2%, no wrong value that changes a traffic-light color, at least 10 of the 14 metrics with data per company. Everything else below is my reading of it.

## Companies

`python -m scripts.draw_verification_set 4` → `results/phase8a/verification_draw_4.txt`: **FIVE, ABT, AMD, DIS, SBUX** (seed 20261124; pool 36 = universe minus the 20 already used, minus CRM, MCD, TGT, ABBV, whose tags were looked at while designing rules). Filings: latest 10-K and the one three years earlier (10 company-years). Their SEC facts were used earlier in the Layer 2 runs, but nothing about them was compared with a document. Pool and engine come from the same universe: this estimates accuracy for similar large US companies, not for every US filer.

## Engine rules to be applied

1. **D&A.** For each year take the largest of the total tags (`DepreciationDepletionAndAmortization`, `DepreciationAmortizationAndAccretionNet`, `DepreciationAndAmortization`). Discard it when smaller than either of its own components (`Depreciation`, `AmortizationOfIntangibleAssets`). With no total: `Depreciation` + `AmortizationOfIntangibleAssets` + capitalized-software amortization, requiring `Depreciation` and at least one amortization component. Otherwise unknown. `Depreciation` alone is no longer used as D&A.
2. **Interest.** When the interest value equals, in absolute value, the net interest tag (`InterestIncomeExpenseNonoperatingNet`, `InterestIncomeExpenseNet`) and an interest-income tag is non-zero that year, it is unknown. Known limit: companies that tag net interest as `InterestExpense` and tag neither net nor income (PEP, SPGI) cannot be caught this way.
3. **Verdict** only with ≥ 10 of the 14 metrics rated; otherwise "insufficient data".

## Which 10-K line is each figure

Consolidated statements of Item 8. Parent-company scope unless stated. Where a company presents several lines, the rule is applied literally.

| Figure | 10-K line | If not presented |
|---|---|---|
| revenue | Total revenues / total net revenue (the total line, including other income when the statement's only total includes it) | none |
| cost_of_revenue | Total cost-of-sales line; else the sum of lines that are cost of goods, products or services sold, as presented. Store operating, SG&A, D&A and amortization lines are not included unless they are inside that line/total | none |
| gross_profit | Gross profit/margin line; else revenue − cost_of_revenue | none |
| sga_expense | SG&A line; else selling (and marketing) + G&A lines. A lone G&A line is not SG&A | none |
| research_and_development | R&D line; else total R&D expense disclosed in the notes/MD&A | none |
| depreciation_and_amortization | Sum of operating-activities lines for depreciation/depletion and amortization of PP&E, intangibles and software. Excludes debt-discount, content, lease and inventory-step-up amortization and stock compensation | none |
| interest_expense | Gross interest expense (after capitalized interest, before interest income): face line if gross, else the notes | if only a net figure exists anywhere: none, and an engine value equal to the net is wrong |
| operating_income | Operating income/profit/earnings line | none |
| pretax_income | Line from which income taxes are subtracted | none |
| income_tax_expense | Provision; expense positive, benefit negative, whatever sign the statement uses | none |
| net_income | Net income attributable to the parent, before preferred dividends, including discontinued operations | none |
| eps_diluted | Total diluted EPS attributable to common, as filed | none |
| receivables_net | Receivables line of current assets | none |
| current_assets, current_liabilities, total_assets | Total lines | none |
| long_term_debt | Noncurrent long-term debt/borrowings line, including leases only if that line does | none |
| total_liabilities | Total liabilities line; else total assets − total equity − redeemable NCI | — |
| stockholders_equity | Equity attributable to the parent, including preferred | — |
| preferred_stock_value | Preferred stock line; a dash or "none issued" = 0 | 0 is accepted only if the filing shows none outstanding; engine missing = no data |
| retained_earnings | Retained earnings / accumulated deficit | none |
| treasury_stock_value | Treasury stock at cost, absolute value | none |
| operating/investing/financing_cash_flow | Net cash lines (total; including discontinued when that is the total line) | none |
| capex | Purchases of PP&E / capital expenditures line | none |
| stock_repurchases | Gross repurchases line; if only a net line exists, the gross amount from the equity statement/notes, else not comparable | none |

Inputs of the 14 metrics: revenue, gross_profit, sga_expense, research_and_development, depreciation_and_amortization, interest_expense, operating_income, net_income, long_term_debt, total_liabilities, stockholders_equity, total_assets, preferred_stock_value, capex, operating_cash_flow.

## Classification of each figure

- **Correct**: equal within the 10-K's own rounding, or absent in both. Absent-in-both is listed apart and **not** counted in any rate.
- **No data**: the 10-K has the figure, the engine does not.
- **Wrong**: both have it and they differ; or the engine has a value and, under the table above, the 10-K has none.
- **Not read**: my reader could not find the line. Fixed by hand-adding the line pattern *from the document only*, logged, before any engine comparison (below). If a figure is still unread, it counts as **wrong** if the engine has a value.

Rates: wrong ÷ (correct + wrong), and no data ÷ (correct + no data + wrong).

## Criterion (all must hold)

1. Wrong rate ≤ 2.0% over **all** figures **and** over the inputs of the 14 metrics.
2. No color change: the 14 metrics are rated (absolute thresholds, no peers) once with engine inputs and once with 10-K inputs. Both rated and different = change. Engine rates a metric whose 10-K input does not exist under the table = change. Engine unknown = no data, not a change.
3. Every one of the 10 company-years has ≥ 10 of 14 metrics rated by the engine, using data filed up to that 10-K's date.

Reported also: bounds for the wrong rate (Wilson 95% on figures — optimistic because errors cluster by company — and a company-resampled bootstrap interval) and results per company. With 5 companies the interval is wide whatever the outcome.

## Procedure

1. Rules 1–3 implemented; every change compared with `python -m scripts.check_regression`.
2. Engine committed (frozen).
3. Line patterns written looking only at the documents; `verify_10k read set4` prints the 10-K side with no engine value, and its arithmetic checks are done there. Patterns committed.
4. `python -m scripts.verify_10k set4 _firstpass` is run once. No engine or pattern change afterwards; if a reading error is found later it is reported beside the unchanged first-pass result, not replaced.
5. Criterion met → Layer 1 closed as beta with the first-pass error rate. Not met → said so; this remains the last round, the user decides.

## Target B calibration

Sigmoid calibration fitted on out-of-fold predictions of the same time-ordered, purged inner folds as the hyperparameter search (pooled); base model refitted on the whole training window. If there is no usable inner fold, or the pooled labels have one class, the fold is left uncalibrated and counted. Hyperparameter search and calibration share those folds, so calibration can be mildly optimistic; the outer test rows are not touched. Primary specification unchanged (`annual_12m`). The holdout was already seen.
