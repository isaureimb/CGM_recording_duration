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
WEEKEND_DAYS = (5, 6)  # Saturday, Sunday (pandas day_of_week)
NIGHT_HOURS = (0, 4)  # ends before the early-morning excursions (05-08 h) of days 1, 2, 5, 6


# ---------------------------------------------------------------------------
# Day-level summaries
# ---------------------------------------------------------------------------

def daily_summary(cgm: pd.DataFrame) -> pd.DataFrame:
    """One row per (participant, study day) with sufficient statistics and day-level metrics.

    Columns: user_id, day, date, dow (0=Mon), weekend, n, s (sum), ss (sum of
    squares), mean, sd, cv [%], night_mean (00:00-04:00), coverage (fraction of 96 bins).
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
    """One-way random-effects ANOVA variance components on a balanced subjects x days matrix.

    Works on stacked matrices too (shape (..., n_subjects, n_days)), which is used
    for bootstrapping. With `remove_day_effect`, a fixed effect of study day
    (common to all participants, e.g. population drift) is removed first
    (two-way ANOVA without interaction), so sigma2_w only contains each
    participant's idiosyncratic day-to-day variation.

    Returns sigma2_b, sigma2_w, icc (ICC(1), single day), and the mean squares.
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
    """Reliability of the mean of k parallel days given single-day reliability `icc`."""
    k = np.asarray(k, dtype=float)
    return k * icc / (1 + (k - 1) * icc)


def days_required(r, sigma2_w, sigma2_b):
    """Days D needed so the D-day mean correlates r with the true mean (Singh et al. 2024).

    D = r^2 / (1 - r^2) * sigma2_w / sigma2_b. Equivalent to inverting Spearman-Brown
    with target reliability r^2.
    """
    r2 = np.asarray(r, dtype=float) ** 2
    return r2 / (1 - r2) * sigma2_w / sigma2_b


def icc_from_split_correlations(k, corr, k_ref):
    """Single-day ICC fitted to correlations between disjoint k-day and k_ref-day pooled estimates.

    Under the parallel-measures model corr(k, k_ref) = sqrt(R_k * R_kref), with
    R_k given by Spearman-Brown. Fitted by least squares on a fine grid; this
    yields an "effective" ICC for metrics (like pooled CV) that are not means of
    daily values.
    """
    grid = np.linspace(1e-3, 0.999, 9990)
    pred = np.sqrt(spearman_brown(grid[:, None], np.asarray(k)[None]) * spearman_brown(grid[:, None], k_ref))
    return float(grid[np.argmin(((pred - np.asarray(corr)[None]) ** 2).sum(1))])


# ---------------------------------------------------------------------------
# Resampling of days
# ---------------------------------------------------------------------------

def random_day_split_correlations(N, S, SS, ks, k_ref, n_rep, rng) -> pd.DataFrame:
    """Reliability of pooled k-day estimates by resampling days.

    For each repetition every participant gets an independent random permutation
    of their days; the first k days give the estimate, the `k_ref` days ranked
    just after max(ks) give a reference disjoint from every estimate, and the
    full period gives a second (overlapping) reference. Returns one row per (rep, k, metric) with Pearson correlations
    across participants: `r_disjoint` (vs the k_ref-day reference) and `r_full`
    (vs all days).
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
    """All subsets of `days` of each size in `ks`, as tuples, with a consecutive-days flag."""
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
    """
    R = pd.DataFrame(Y).corr().to_numpy()
    d = Y.shape[1]
    return pd.DataFrame([{"lag": lag, "corr": np.mean(np.diag(R, lag)), "n_pairs": d - lag} for lag in range(1, d)])


def subset_category_metrics(est, ref, member, n_draws: int, rng, n_boot: int = 1000) -> dict:
    """Error metrics of a category of day subsets, each participant weighted equally.

    est: n_subsets x participants estimates; ref: participants; member:
    n_subsets x participants boolean (subset belongs to the category for that
    participant, e.g. "contains no weekend day"). MAE, RMSE and bias average the
    errors of a participant's member subsets first, then across participants
    (participant-bootstrap CI on MAE). Pearson r is averaged over `n_draws`
    random draws of one member subset per participant.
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
    err = est - ref
    with np.errstate(invalid="ignore", divide="ignore"):  # r is NaN for a constant prediction
        r = _pearson_rows(est, ref)
    return {"mae": np.abs(err).mean(-1), "rmse": np.sqrt((err ** 2).mean(-1)), "bias": err.mean(-1),
            "sd_err": err.std(-1, ddof=1), "pearson_r": r}


def error_metrics(est, ref, boot_idx: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """MAE, RMSE, bias (est - ref), SD of error (bias-free RMSE) and Pearson r.

    With `boot_idx` (from `bootstrap_indices`), adds percentile CIs `<metric>_lo`
    and `<metric>_hi`. Using the same `boot_idx` for every method makes CIs of
    different methods paired.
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
COL_WIDTH = 3.4  # inches, single column of a two-column paper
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
