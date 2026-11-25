# Buffett Engine

Type a US stock ticker and get a green / yellow / red report built from 14 Warren Buffett financial metrics, using ten years of SEC filings.

No LLM and no paid APIs: plain Python, the free SEC EDGAR API and yfinance (prices).

## How it works

**Layer 1 – Rule engine (the product).** Reads the company's SEC filings, computes 14 metrics and scores each one against fixed thresholds from the book. A verdict needs at least 10 of the 14 metrics; otherwise the report says "insufficient data" instead of guessing.

**Layer 2 – ML validation (the experiment).** Tests whether machine learning adds value beyond the rules, using LightGBM and logistic regression on 60 companies.

```
Ticker -> SEC filings -> 14 metrics -> traffic-light verdict -> ML check
```

## Results

| Question | Result |
|---|---|
| Is Layer 1 accurate? | 7 of 236 checked figures were wrong (3.0%, plausible range 0-6%), from a blind draw of 5 companies checked against the real 10-Ks |
| Target A: do good companies stay good? (ROE >= 15% and gross margin >= 40% for 3 years) | AUC 0.817 for LightGBM vs 0.816 for the one-line "meets today" rule on new years; 0.825 vs 0.843 on new companies. ML does not beat the simple rule |
| Target B: does the score predict returns vs the S&P 500 over 12 months? | AUC 0.537, 95% interval 0.442-0.629. Chance is 0.5, so no signal was detected; the sample is too small to rule out a small effect |

Validation: walk-forward cross-validation with a one-year embargo (new years), GroupKFold by company (new companies), time-ordered Optuna tuning, calibration, and bootstrap intervals. Baselines are always compared.

## Limitations

- Delisted companies are missing (no prices), so survivorship bias cannot be measured.
- Only 60 companies and 16 annual cohorts: AUC intervals are about +/-0.1.
- The 2024-2025 holdout was already seen; a clean one needs 2026 entries.
- 13 of 60 companies get no verdict because fewer than 10 metrics were available.
- Industry comparison was dropped: only 18 of 60 companies reached 5 peers, and the pre-set criterion was 36.
- yfinance is not an official API and can change without notice.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # then edit SEC_USER_AGENT with your name and email
streamlit run app.py        # local web app
pytest                      # automated tests
python -m scripts.check_regression   # regression check against the 10-K verifications
```

The SEC requires a User-Agent with your contact details. It lives in `.env`, which is never committed.

## Project layout

- `app.py` – Streamlit web page
- `src/` – engine: EDGAR client, metrics, scorer, reports; `src/ml/` holds Layer 2
- `scripts/` – measurements, verifications and experiments
- `tests/` – automated tests
- `docs/` – the brief, the metrics guide and one validation note per phase
- `config/` – thresholds and metric explanations
- `frozen/` – read-only data copy used by the regression check

## Data sources

SEC EDGAR XBRL API (financials, free, no key) and yfinance (prices). Metric thresholds come from `docs/Buffett_Metrics_Guide.xlsx`.
