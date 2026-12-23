# Data documentation

## Raw files (`data/raw/`, not modified)

| File | Source | Used for |
|----------------|------------------|-------------|
| `Inflation-data.xlsx` | World Bank, Global Database of Inflation (Ha, Kose and Ohnsorge), April 2025 version, sheet `hcpi_m` (monthly headline CPI index) | Inflation for 183 countries, 1970–2025 |
| `CMO-Historical-Data-Monthly.xlsx` | World Bank Commodity Markets "Pink Sheet", updated 2 May 2025: Brent crude (`Monthly Prices`), Energy and Food indices (`Monthly Indices`) | Commodity predictors |
| `CPIAUCNS.csv` | FRED (St. Louis Fed), US CPI-U, all items, not seasonally adjusted | United States CPI (the workbook's US series is a copy of the UK series) |
| `country_groups.csv` | IMF advanced-economy vs emerging-and-developing classification, 187 countries (38 advanced, 149 emerging) | Country grouping |

Notebook `01_get_data.ipynb` checks each file against a pinned SHA-256 hash.

## Processed files (`data/processed/`, created by notebook 02)

- `model_ready.csv`: one row per country-month; inflation features, commodity features, target and an `extreme` flag.
- `country_month_panel.csv`: the complete monthly calendar before dropping incomplete rows.
- `excluded_countries.csv`: countries left out, with the reason.
- `cleaning_log.csv`: row and country counts after each cleaning rule.

## Variables

| Variable | Definition |
|------------------|----------------------|
| `infl_headline` | Year-on-year headline CPI inflation (%) in month t |
| `target_infl_t_plus_6` | Target: inflation in month t+6 |
| `infl_lag1`, `infl_lag3`, `infl_lag12` | Inflation 1, 3 and 12 months before t (all information up to t−1) |
| `infl_trend_3m`, `infl_trend_6m` | Inflation at t−1 minus inflation at t−4 and t−7 |
| `oil_chg_1m_lag1`, `oil_chg_3m_lag1` | Brent price change (%) over 1 and 3 months, ending t−1 |
| `energy_idx_chg_1m_lag1` | Energy index change (%) over 1 month, ending t−1 |
| `food_idx_chg_1m_lag1`, `_3m_`, `_12m_` | Food index change (%) over 1, 3 and 12 months, ending t−1 |
| `emerging` | 1 if the country is classified as emerging or developing |
| `extreme` | 1 if \|inflation\| exceeds 50% in t−1 or t+6 (excluded from modelling) |

All lags and targets are calendar shifts on a complete monthly calendar per country, so a gap in a country's series
yields a missing value rather than a lag built across the gap.

## Exclusions and limitations

- Gabon, Djibouti: the workbook's headline series are copies of Finland's and Czechia's, so both are dropped.
  The United States series is a copy of the UK series and is rebuilt from FRED.
- British Virgin Islands (rate, 29 months only), New Caledonia, Puerto Rico, Taiwan: no usable CPI series.
- Australia, New Zealand, Andorra: not in the monthly sheet (quarterly or missing), so the advanced group has 36 countries.
- Commodity prices are global and identical across countries in a month: they capture global shocks, not country-specific exposure.
- Prices are in US dollars and are not adjusted for exchange rates.
- Many emerging economies enter only after 2009, so they have no training rows; see the "seen countries only" robustness check.
