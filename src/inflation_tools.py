"""Shared code for the inflation-forecasting notebooks.

Everything that more than one notebook needs lives here and is imported, rather than copied:
project paths, the design settings of the main run, the predictor lists, error measures,
the time-ordered cross-validation splits, the model grids, the Diebold-Mariano test and the
figure style.

Install once from the project folder with ``pip install -r requirements.txt`` (which runs
``pip install -e .``). The notebooks can then import this module from any working directory.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Project paths: found from this file's own location (src/ sits in the project folder),
# so they are right whichever folder a notebook is started from.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# ---------------------------------------------------------------------------
# Design settings
# ---------------------------------------------------------------------------
SEED = 0
HORIZON = 6        # forecast horizon in months
EXTREME = 50.0     # |inflation| above this (% y/y) is excluded from fitting and scoring
MAIN_RUN = dict(sample_start="1987-07-01", train_end="2009-06-01", eval_start="2010-01-01", extreme=EXTREME)

TARGET = "target_infl_t_plus_6"
INFL = ["infl_lag1", "infl_lag3", "infl_lag12", "infl_trend_3m", "infl_trend_6m"]
COMM = ["oil_chg_1m_lag1", "oil_chg_3m_lag1", "energy_idx_chg_1m_lag1",
        "food_idx_chg_1m_lag1", "food_idx_chg_3m_lag1", "food_idx_chg_12m_lag1"]
FEATURE_SETS = {"inflation_only": INFL + ["emerging"],
                "inflation_plus_commodities": INFL + COMM + ["emerging"]}
FULL_FS = "inflation_plus_commodities"

PERIODS = {"2010-2014": ("2010-01-01", "2014-12-31"), "2015-2019": ("2015-01-01", "2019-12-31"),
           "2020-2021": ("2020-01-01", "2021-12-31"), "2022-2024": ("2022-01-01", "2024-12-31")}
GROUPS = {"all": lambda p: p,
          "advanced": lambda p: p[p.emerging == 0],
          "emerging": lambda p: p[p.emerging == 1]}
GROUP_TITLE = {"all": "All countries", "advanced": "Advanced", "emerging": "Emerging"}


def load_model_ready():
    """The country-month table written by notebook 02."""
    return pd.read_csv(PROCESSED / "model_ready.csv", parse_dates=["date"])


def filter_sample(data, sample_start, extreme=EXTREME):
    """Rows from sample_start on, without extreme inflation in t-1 or t+6."""
    d = data[data.date >= pd.Timestamp(sample_start)]
    return d[(d.infl_lag1.abs() <= extreme) & (d[TARGET].abs() <= extreme)].reset_index(drop=True)


def split_sample(data, sample_start, train_end, eval_start, extreme=EXTREME):
    """Training rows (before train_end) and evaluation rows (from eval_start), cut by calendar date."""
    d = filter_sample(data, sample_start, extreme)
    train = d[d.date < pd.Timestamp(train_end)].reset_index(drop=True)
    later = d[d.date >= pd.Timestamp(eval_start)].reset_index(drop=True)
    return train, later


# ---------------------------------------------------------------------------
# Error measures and cross-validation
# ---------------------------------------------------------------------------
def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def month_cv_splits(df, n_splits=4, gap=6):
    """Expanding-window folds over calendar months (all countries of a month stay together),
    with a gap of `gap` months between the fitting and validation months of each fold."""
    months = np.sort(df.date.unique())
    rows_by_month = df.groupby("date").indices
    out = []
    for tr_m, va_m in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(months):
        out.append((np.concatenate([rows_by_month[m] for m in months[tr_m]]),
                    np.concatenate([rows_by_month[m] for m in months[va_m]])))
    return out


# ---------------------------------------------------------------------------
# Models: each grid is a list of (params, factory) pairs; a factory returns a fresh, unfitted model.
# Scaling and PCA sit inside a pipeline, so they are re-fitted on the training part of every fold.
# ---------------------------------------------------------------------------
def model_grid(model, n_features=None):
    if model == "ols":
        return [({}, lambda: make_pipeline(StandardScaler(), LinearRegression()))]
    if model == "ridge":
        return [({"alpha": float(a)}, lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)))
                for a in np.logspace(-2, 3, 12)]
    if model == "pca_regression":
        return [({"n_components": k},
                 lambda k=k: make_pipeline(StandardScaler(), PCA(n_components=k), LinearRegression()))
                for k in [2, 3, 4, 5, 6, 8] if n_features is None or k <= n_features]
    if model == "random_forest":
        return [({"min_samples_leaf": l, "max_features": m},
                 lambda l=l, m=m: RandomForestRegressor(n_estimators=200, min_samples_leaf=l, max_features=m,
                                                        n_jobs=2, random_state=SEED))
                for l in [10, 30, 100] for m in [0.5, 1.0]]
    if model == "gradient_boosting":
        return [({"learning_rate": lr, "max_leaf_nodes": n, "min_samples_leaf": s},
                 lambda lr=lr, n=n, s=s: HistGradientBoostingRegressor(
                     loss="absolute_error", learning_rate=lr, max_leaf_nodes=n, min_samples_leaf=s,
                     max_iter=300, early_stopping=False, random_state=SEED))
                for lr in [0.05, 0.1] for n in [15, 31] for s in [50, 200]]
    raise KeyError(model)


def make_estimator(model, params, n_features=None):
    """A fresh, unfitted model with the given settings."""
    for p, make in model_grid(model, n_features):
        if p == params:
            return make()
    raise KeyError((model, params))


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------
def dm_test(d, h=HORIZON, lags=5):
    """Mean of the loss differences d, the DM statistic (Newey-West variance with `lags` lags and the
    Harvey-Leybourne-Newbold correction) and its two-sided p-value from a t distribution with T-1 df."""
    d = np.asarray(d, float)
    T = len(d)
    mean = d.mean()
    dc = d - mean
    var = dc @ dc / T
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k] / T)
    stat = mean / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return mean, stat, 2 * (1 - stats.t.cdf(abs(stat), T - 1))


def monthly_loss_gap(sub, col_a, col_b, loss="abs"):
    """Loss of forecast col_a minus loss of col_b, averaged across countries within each month.
    Positive values mean col_b has the lower loss."""
    ea, eb = sub[col_a] - sub[TARGET], sub[col_b] - sub[TARGET]
    la, lb = (ea.abs(), eb.abs()) if loss == "abs" else (ea ** 2, eb ** 2)
    return (la - lb).groupby(sub.date).mean().sort_index()


# ---------------------------------------------------------------------------
# Figures: grayscale-friendly style, saved as PNG and PDF in results/figures/
# ---------------------------------------------------------------------------
INK, MID, LIGHT = "#1a1a1a", "#7a7a7a", "#c4c4c4"


def set_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110})


def save_figure(fig, name, show=True):
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    if show:
        plt.show()


# ---------------------------------------------------------------------------
# LaTeX tables for the paper: written from the result files, so no number in the paper is typed by hand
# ---------------------------------------------------------------------------
LATEX = TABLES / "latex"


def write_latex_table(name, header, rows, align):
    """Write a booktabs `tabular` to results/tables/latex/<name>.tex. A row equal to "midrule" draws a rule."""
    LATEX.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "midrule" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (LATEX / f"{name}.tex").write_text("\n".join(lines) + "\n")
    return LATEX / f"{name}.tex"
