# Can lagged inflation and global commodity prices predict inflation across countries?

Advanced Data Analytics (UNIL/HEC Lausanne), individual project.

**Question.** Can last months' inflation and global commodity prices forecast a country's headline inflation six months
ahead? Does accuracy differ between advanced and emerging economies? Which of five approaches (last-month benchmark, OLS,
ridge, PCA regression, random forest) improves most reliably on the benchmark, out of sample, chronologically?

## Repository layout

```
data/raw/          original files, unchanged (World Bank inflation and commodity
                   workbooks, FRED US CPI, country groups)
data/processed/    tables created by notebook 02
data/README.md     sources, variable definitions, exclusions, limitations
notebooks/         01_get_data -> 02_clean_data -> 03_model -> 04_figures ->
                   05_extensions (run in this order)
src/inflation_tools.py
                   shared code imported by the notebooks (paths, predictors, models,
                   error measures, Diebold-Mariano test, figure style)
pyproject.toml     makes src/inflation_tools.py installable, so notebooks can import it
results/tables/    every number in the paper (CSV); results/tables/latex/ holds the
                   paper's tables as LaTeX, written by notebooks 04 and 05
results/figures/   all figures (PNG), including those used in the paper
results/Results_summary.pdf
                   written summary of all results, with key tables and figures
paper/Inflation_Paper.pdf
                   the research paper (SIAM style); its figures and tables come from results/
project_video/     link to the recorded presentation (also given below)
```

## Presentation

The recorded presentation of the project is available on Google Drive:
https://drive.google.com/file/d/1VI6fjzQTsJLk-ScisCF94_cdLH6Ao3VS/view?usp=sharing

## How to reproduce

```bash
# from the project folder: installs the packages and the shared module (pip install -e .)
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace \
    01_get_data.ipynb 02_clean_data.ipynb 03_model.ipynb \
    04_figures.ipynb 05_extensions.ipynb
```

Run `pip install -r requirements.txt` once, from the project folder, before opening the notebooks; after that the
notebooks find the project folder by themselves, whichever folder they are started from (for example `/files` on
Nuvolos). Each notebook runs top to bottom from a fresh kernel.

**Computing resources.** Everything runs in the course's Nuvolos workspace; no other hardware, cloud service or licence is
needed. Approximate running times there: notebooks 01, 02 and 04 under a minute each, 03 about 10 minutes, 05 about
10–15 minutes (about 25–30 minutes in total). All random processes use a fixed seed. Notebook 01 only checks the raw files and, if `REFRESH_FRED = True`, re-downloads the US CPI.

## Design in one paragraph

Target: headline CPI inflation (% y/y) six months ahead, for 181 countries (36 advanced, 145 emerging). Predictors use
information up to month t−1 only: inflation lags and trends, lagged changes in Brent, energy and food prices, and an
emerging-country dummy. Models are trained on months before 2009-06, with a gap, and evaluated on 2010-01 to 2024-09.
Hyper-parameters are tuned by time-ordered cross-validation inside the training years only. Rows with inflation above
50% are excluded from fitting and scoring. Accuracy is reported as MAE and RMSE, with Diebold–Mariano tests on loss
differences averaged across countries within each month. Five robustness runs are reported in full.

## Main results (evaluation years, MAE in percentage points)

| | All | Advanced | Emerging |
|------------------|---------|---------|---------|
| Benchmark (last month's inflation) | 2.212 | 1.275 | 2.477 |
| Random forest, inflation only | 2.185 (+1.2%) | 1.157 (+9.3%) | 2.475 (+0.1%) |
| Random forest, inflation + commodities | **2.073 (+6.3%)** | **1.086 (+14.8%)** | **2.352 (+5.1%)** |

OLS, ridge and PCA regression do not reliably beat the benchmark (gains between −3% and +7%, none significant on
absolute errors). Only the random forest with commodities is significantly better than the benchmark on absolute errors
(Diebold–Mariano p = 0.010 overall); on squared errors its advantage is stronger (p < 0.001), and the linear models also
beat the benchmark overall, i.e. they reduce the largest misses but not the typical one. Gains are concentrated in
2020–2024 and in high-inflation episodes. See `results/tables/` for everything else.

## Extensions (notebook 05)

Three changes are tested after the main results: predicting the *change* in inflation instead of its level,
re-estimating the models every January on all data available at the time, and gradient boosting (absolute-error loss)
plus equal-weight forecast averages. Every choice is made on the pre-2009 training years first; the variant with the
lowest validation error (yearly re-estimated gradient boosting on the change target, with commodities) was named
before the evaluation years were scored, and all 26 variants are reported (`results/tables/extension_*.csv`).

| MAE, 2010–2024 (gain) | All | Advanced | Emerging |
|------------------|---------|---------|---------|
| Benchmark | 2.212 | 1.275 | 2.477 |
| Main model: random forest, fixed | 2.073 (+6.3%) | 1.086 (+14.8%) | 2.352 (+5.1%) |
| Selected extension: gradient boosting, change target, yearly re-estimation | **1.996 (+9.8%)** | 1.124 (+11.9%) | **2.242 (+9.5%)** |

The selected extension beats the main model overall (Diebold–Mariano p = 0.005) and in emerging economies
(p < 0.001), but not in advanced economies (p = 0.18). Yearly re-estimation and gradient boosting help almost
everywhere; the change target helps gradient boosting in validation but not the tree models in the evaluation years. With these changes the gap between
advanced and emerging economies narrows from 15% vs 5% to 12% vs 9%.
