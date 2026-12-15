"""Statistical baselines: variance components, reliability, day-resampling, error metrics.

Conventions
-----------
- Day-level summaries are computed per (participant, study day) from 15-min bins.
- Pooled statistics over a set of days (mean, SD, CV over all readings of those
  days) are computed from per-day sufficient statistics (count, sum, sum of
  squares), which makes resampling thousands of day subsets cheap and gives
  exactly the same values as `features.window_features` (`mean`, `cv`).
- Reliability follows classical test theory. With one-way random-effects
  variance components sigma2_b (between participants) and sigma2_w (within
  participant, between days), the reliability of a k-day mean is the
  Spearman-Brown value R_k = k*ICC / (1 + (k-1)*ICC), i.e. the squared
  correlation between the k-day mean and the participant's true long-run mean.
  Solving R_k = r^2 for k gives the variance-ratio formula of Singh et al.
  (medRxiv 2024): D = r^2 / (1 - r^2) * sigma2_w / sigma2_b.
"""

from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

STATS_DIR = C.RESULTS_DIR / "stats"
WEEKEND_DAYS = (5, 6)  
NIGHT_HOURS = (0, 4)  # ends before the early-morning excursions (05-08 h) of days 1, 2, 5, 6


# ---------------------------------------------------------------------------
# Day-level summaries
# ---------------------------------------------------------------------------

def daily_summary(cgm: pd.DataFrame) -> pd.DataFrame:
    """Summarise the CGM data day by day: one row per (participant, study day).

    Parameters:
    cgm : DataFrame: Output of 'build_cgm_window'.

    Returns:
    DataFrame
        Columns:
          user_id, day   participant and study day (1..12)
          date           local calendar date of the day (midnight)
          dow            day of week (0 = Monday, ..., 6 = Sunday)
          weekend        1 if dow is in WEEKEND_DAYS, else 0
          n              number of filled 15-min bins that day
          s, ss          sum and sum of squares of glucose (sufficient statistics)
          mean, sd, cv   daily mean (mmol/L), SD (mmol/L) and CV (%)
          night_mean     mean glucose during NIGHT_HOURS (00:00-04:00)
          coverage       fraction of the 96 daily bins that are filled
    """
    g = cgm.assign(sq=cgm["glucose"] ** 2,
                   night=cgm["glucose"].where(cgm["time"].dt.hour.between(*NIGHT_HOURS, inclusive="left")))
    d = g.groupby(["user_id", "day"]).agg(
        date=("time", "min"), n=("glucose", "size"), s=("glucose", "sum"), ss=("sq", "sum"),
        sd=("glucose", "std"), night_mean=("night", "mean")).reset_index()
    d["date"] = d["date"].dt.normalize()
    d["dow"] = d["date"].dt.day_of_week
    d["weekend"] = d["dow"].isin(WEEKEND_DAYS).astype(int)
    d["mean"] = d["s"] / d["n"]
    d["cv"] = 100 * d["sd"] / d["mean"]
    d["coverage"] = d["n"] / C.BINS_PER_DAY
    return d


def day_matrix(daily: pd.DataFrame, col: str) -> np.ndarray:
    """Participants x study days matrix of `col` (rows sorted by user_id, columns by day)."""
    return daily.pivot(index="user_id", columns="day", values=col).sort_index().to_numpy(dtype=float)


def pooled_from_sums(n, s, ss):
    """Pooled mean, SD (ddof=1) and CV [%] from summed count, sum and sum of squares."""
    mean = s / n
    sd = np.sqrt(np.maximum(ss - s * mean, 0) / (n - 1))
    return mean, sd, 100 * sd / mean


def pooled_over_days(N, S, SS, mask):
    """Pooled (mean, sd, cv) per participant over the days selected by boolean `mask`.

    N, S, SS: participants x days arrays of per-day count, sum, sum of squares.
    mask: broadcastable to N (e.g. participants x days, or (..., participants, days)).
    """
    return pooled_from_sums((N * mask).sum(-1), (S * mask).sum(-1), (SS * mask).sum(-1))


# ---------------------------------------------------------------------------
# Variance components and reliability
# ---------------------------------------------------------------------------

def variance_components(Y: np.ndarray, remove_day_effect: bool = False) -> dict:
    """Split the variance of a daily metric into between-person and within-person parts.

    - sigma2_b: how much participants differ from each other (between-person variance).
    - sigma2_w: how much a participant varies from one day to the next (within-person variance).
    - ICC(1) = sigma2_b / (sigma2_b + sigma2_w): reliability of ONE day.

    Parameters:
    Y : array, shape (..., n_subjects, n_days)
        Balanced matrix (no NaN) of a daily metric. Extra leading dimensions are
        treated as independent matrices (used to process many bootstrap
        resamples at once).
    remove_day_effect : bool
        Remove the day-of-study effect before estimating sigma2_w.

    Returns:
    dict
        sigma2_b, sigma2_w, icc, msb, msw.
    """
    Y = np.asarray(Y, dtype=float)
    n, d = Y.shape[-2:]
    row = Y.mean(-1, keepdims=True)
    msb = d * ((row - Y.mean((-2, -1), keepdims=True)) ** 2).sum((-2, -1)) / (n - 1)
    resid = Y - row
    if remove_day_effect:
        resid = resid - resid.mean(-2, keepdims=True)
        msw = (resid ** 2).sum((-2, -1)) / ((n - 1) * (d - 1))
    else:
        msw = (resid ** 2).sum((-2, -1)) / (n * (d - 1))
    s2b = np.maximum((msb - msw) / d, 0)
    return {"sigma2_b": s2b, "sigma2_w": msw, "icc": s2b / (s2b + msw), "msb": msb, "msw": msw}


def spearman_brown(icc, k):
    """Reliability of the mean of k parallel days given single-day reliability 'icc'."""
    k = np.asarray(k, dtype=float)
    return k * icc / (1 + (k - 1) * icc)


def days_required(r, sigma2_w, sigma2_b):
    """Days D needed so the D-day mean correlates r with the true mean."""
    r2 = np.asarray(r, dtype=float) ** 2
    return r2 / (1 - r2) * sigma2_w / sigma2_b


def icc_from_split_correlations(k, corr, k_ref):
    """Single-day ICC fitted to correlations between disjoint k-day and k_ref-day pooled estimates."""
    grid = np.linspace(1e-3, 0.999, 9990)
    pred = np.sqrt(spearman_brown(grid[:, None], np.asarray(k)[None]) * spearman_brown(grid[:, None], k_ref))
    return float(grid[np.argmin(((pred - np.asarray(corr)[None]) ** 2).sum(1))])


# ---------------------------------------------------------------------------
# Resampling of days
# ---------------------------------------------------------------------------

def random_day_split_correlations(N, S, SS, ks, k_ref, n_rep, rng) -> pd.DataFrame:
    """Empirical reliability of k-day estimates, obtained by drawing days at random.

    For each repetition, the days of EACH participant are shuffled independently.
    In that random order:
      - the first k days give the k-day estimate (for every k in `ks`);
      - the `k_ref` days ranked just after max(ks) give a reference that never
        shares a day with any estimate ("disjoint" reference);
      - all days give a second, "full" reference, which overlaps with the estimate.
    The Pearson correlation across participants between estimate and reference
    measures how reliable k days are.

    Parameters:
    N, S, SS : arrays, shape (n_subjects, n_days)
        Per-day count, sum and sum of squares of glucose (from `daily_summary`).
    ks : list[int]
        Numbers of estimate days to test (e.g. [1, 2, 3, 5, 7]).
    k_ref : int
        Number of days in the disjoint reference.
    n_rep : int
        Number of random repetitions.
    rng : np.random.Generator
        Random generator (seeded by the caller for reproducibility).

    Returns:
    DataFrame
        One row per (rep, k, metric) with metric in {"mean", "cv"}:
          r_disjoint  correlation with the k_ref-day disjoint reference
          r_full      correlation with all days.
    """
    n_sub, n_days = N.shape
    full = dict(zip(("mean", "sd", "cv"), pooled_over_days(N, S, SS, np.ones_like(N, dtype=bool))))
    rows = []
    for rep in range(n_rep):
        rank = rng.random((n_sub, n_days)).argsort(1).argsort(1)  # rank of each day in a random order
        ref = dict(zip(("mean", "sd", "cv"), pooled_over_days(N, S, SS, (rank >= max(ks)) & (rank < max(ks) + k_ref))))
        for k in ks:
            est = dict(zip(("mean", "sd", "cv"), pooled_over_days(N, S, SS, rank < k)))
            for m in ("mean", "cv"):
                rows.append({"rep": rep, "k": k, "metric": m,
                             "r_disjoint": np.corrcoef(est[m], ref[m])[0, 1],
                             "r_full": np.corrcoef(est[m], full[m])[0, 1]})
    return pd.DataFrame(rows)


def day_subsets(days, ks):
    """List every possible subset of `days` for each window size in `ks`.
    Used to compare all ways of choosing k input days (e.g. to check whether
    k consecutive days are as informative as k days spread over the period).

    Returns:
    DataFrame
        One row per subset, with columns:
          k            subset size;
          days         tuple of the selected days, in increasing order;
    """
    out = []
    for k in ks:
        for sub in combinations(days, k):
            out.append({"k": k, "days": sub, "consecutive": sub[-1] - sub[0] == k - 1})
    return pd.DataFrame(out)


def lag_correlations(Y: np.ndarray) -> pd.DataFrame:
    """Mean between-participant correlation of a daily metric between two days, by lag |i - j|.

    Y: participants x days. Under the parallel-days model behind Spearman-Brown
    this correlation is constant (= ICC); a decay with lag reveals slow
    within-person changes. Pairwise-complete observations are used.

    Returns:
    DataFrame
        One row per lag (1 .. n_days - 1) with columns:
          lag      distance in days |i - j|;
          corr     mean correlation over the day pairs with that lag;
          n_pairs  number of day pairs averaged (fewer for long lags, so less precise).
    """
    R = pd.DataFrame(Y).corr().to_numpy()
    d = Y.shape[1]
    return pd.DataFrame([{"lag": lag, "corr": np.mean(np.diag(R, lag)), "n_pairs": d - lag} for lag in range(1, d)])


def subset_category_metrics(est, ref, member, n_draws: int, rng, n_boot: int = 1000) -> dict:
    """Prediction error of one category of day subsets, with each participant weighted equally.

    Parameters:
    est : array, shape (n_subsets, n_participants)
        Estimate of the target (e.g. pooled mean of the subset's days) for each
        subset and participant.
    ref : array, shape (n_participants,)
        True target value (e.g. mean over days 8-12).
    member : bool array, shape (n_subsets, n_participants)
        True if the subset belongs to the category for that participant.
    n_draws : int
        Number of random draws used to average the Pearson correlation.
    rng : np.random.Generator
        Random generator for those draws (seeded by the caller).
    n_boot : int
        Number of participant-bootstrap resamples for the MAE confidence interval.

    Returns:
    dict
        n_participants  participants with at least one member subset;
        mae, mae_lo, mae_hi  mean absolute error and its 95% bootstrap CI;
        rmse            root mean squared error;
        bias            mean signed error (est - ref; > 0 = overestimation);
        pearson_r       correlation between estimate and target, averaged over draws.
    """
    err = np.where(member, est - ref, np.nan)
    keep = member.any(0)
    abs_u, sq_u, bias_u = (np.nanmean(f(err[:, keep]), 0) for f in (np.abs, np.square, lambda e: e))
    boot = abs_u[bootstrap_indices(len(abs_u), n_boot)].mean(1)
    rs = []
    for _ in range(n_draws):
        pick = np.where(member[:, keep], rng.random(member[:, keep].shape), -1).argmax(0)
        rs.append(np.corrcoef(est[:, keep][pick, np.arange(keep.sum())], ref[keep])[0, 1])
    return {"n_participants": int(keep.sum()), "mae": abs_u.mean(), "mae_lo": np.quantile(boot, 0.025),
            "mae_hi": np.quantile(boot, 0.975), "rmse": np.sqrt(sq_u.mean()), "bias": bias_u.mean(),
            "pearson_r": float(np.mean(rs))}


# ---------------------------------------------------------------------------
# Error metrics with participant bootstrap
# ---------------------------------------------------------------------------

def bootstrap_indices(n: int, n_boot: int = 1000, seed: int = C.RANDOM_SEED) -> np.ndarray:
    """n_boot x n matrix of participant indices resampled with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis."""
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))


def _metrics(est: np.ndarray, ref: np.ndarray) -> dict:
    """Error metrics of estimates against reference values, computed along the last axis.

    Returns:
    dict
        mae        mean absolute error;
        rmse       root mean squared error (penalises large errors more);
        bias       mean signed error (est - ref; > 0 = overestimation);
        sd_err     SD of the errors (their spread around the bias);
        pearson_r  correlation between est and ref (ranking ability, ignores bias).
    """
    err = est - ref
    with np.errstate(invalid="ignore", divide="ignore"):  
        r = _pearson_rows(est, ref)
    return {"mae": np.abs(err).mean(-1), "rmse": np.sqrt((err ** 2).mean(-1)), "bias": err.mean(-1),
            "sd_err": err.std(-1, ddof=1), "pearson_r": r}


def error_metrics(est, ref, boot_idx: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """Error metrics of one set of estimates, optionally with bootstrap confidence intervals.
    Metrics: MAE, RMSE, bias (mean of est - ref), SD of the error (the RMSE
    once the bias is removed) and Pearson r.

    Returns:
    dict
        mae, rmse, bias, sd_err, pearson_r (floats) and, with `boot_idx`,
        <metric>_lo and <metric>_hi for each of them.
    """
    est, ref = np.asarray(est, dtype=float), np.asarray(ref, dtype=float)
    out = {k: float(v) for k, v in _metrics(est, ref).items()}
    if boot_idx is not None:
        for k, v in _metrics(est[boot_idx], ref[boot_idx]).items():
            out[f"{k}_lo"], out[f"{k}_hi"] = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return out


# ---------------------------------------------------------------------------
# Figure helpers (shared style for all `stats_` figures)
# ---------------------------------------------------------------------------

# Okabe-Ito colour-blind-safe palette, in fixed order.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
COL_WIDTH = 3.4  
REF_SHADE = "#E8E8E8"


def k_colors(ks=C.INPUT_LENGTHS):
    """Ordered single-hue (blue) ramp for input lengths k, light to dark."""
    cmap = mpl.colormaps["Blues"]
    return dict(zip(ks, cmap(np.linspace(0.35, 1.0, len(ks)))))


def apply_paper_style():
    """Matplotlib defaults sized for a single-column figure in a two-column paper."""
    mpl.rcParams.update({
        "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3.5,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.4,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save_figure(fig, name: str) -> list[Path]:
    """Save `fig` as figures/<name>.pdf and .png; returns the paths."""
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = [C.FIGURES_DIR / f"{name}.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def save_table(df: pd.DataFrame, name: str, float_format: str = "%.4g") -> Path:
    """Save `df` as results/stats/<name>.csv."""
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    path = STATS_DIR / f"{name}.csv"
    df.to_csv(path, index=False, float_format=float_format)
    return path
