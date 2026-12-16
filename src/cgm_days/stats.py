"""Statistical baselines without learning (reliability, day resampling) and shared figure style."""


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

    Besides daily metrics, the table stores the sufficient statistics n, s and ss,
    from which the pooled mean and SD of any set of days can be recomputed exactly
    without going back to the readings (see pooled_from_sums).

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.

    Returns:
        DataFrame with columns:
            user_id, day   participant and study day (1-12)
            date           local calendar date (keep local, never in outputs)
            dow, weekend   day of week (0 = Monday) and weekend indicator (0/1)
            n, s, ss       number of bins, sum and sum of squares of glucose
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
    """Reshape one column of daily_summary into a participants x days matrix.

    Parameters:
        daily (DataFrame): output of daily_summary.
        col (str): column to reshape (e.g. "mean", "n").

    Returns:
        ndarray: shape (n_participants, 12); rows sorted by user_id, columns by day.
    """
    return daily.pivot(index="user_id", columns="day", values=col).sort_index().to_numpy(dtype=float)


def pooled_from_sums(n, s, ss):
    """Pooled mean, SD and CV from summed count, sum and sum of squares.

    mean = s / n and SD = sqrt((ss - s * mean) / (n - 1)) (sample SD, as in pandas).
    Tiny negative variances caused by rounding are set to 0. Works element-wise on
    arrays.

    Parameters:
        n, s, ss: summed number of readings, sum and sum of squares of glucose.

    Returns:
        tuple: (mean, sd, cv), cv in %.
    """
    mean = s / n
    sd = np.sqrt(np.maximum(ss - s * mean, 0) / (n - 1))
    return mean, sd, 100 * sd / mean


def pooled_over_days(N, S, SS, mask):
    """Pooled mean, SD and CV of each participant over the days selected by `mask`.

    Days outside the mask are set to 0 before summing over the last axis (days).
    Thanks to broadcasting, many day selections can be evaluated at once, e.g. with
    a mask of shape (n_selections, 1, n_days).

    Parameters:
        N, S, SS (ndarray): participants x days matrices of daily n, s and ss
            (see daily_summary and day_matrix).
        mask (ndarray): boolean or 0/1 day selection, broadcastable to N.

    Returns:
        tuple: (mean, sd, cv) arrays, one value per participant (and per selection).
    """
    return pooled_from_sums((N * mask).sum(-1), (S * mask).sum(-1), (SS * mask).sum(-1))


# ---------------------------------------------------------------------------
# Variance components and reliability
# ---------------------------------------------------------------------------

def variance_components(Y: np.ndarray, remove_day_effect: bool = False) -> dict:
    """Split the variance of a daily metric into between-person and within-person parts.

    One-way random-effects ANOVA: value(i, j) = mu + b_i + e_ij for participant i and
    day j. sigma2_b is the variance of the participants' stable levels, sigma2_w the
    day-to-day variance within a participant, and ICC(1) = sigma2_b / (sigma2_b +
    sigma2_w) is the reliability of a single day. With `remove_day_effect`, a study-day
    effect common to everyone (drift, test-meal days) is removed first (two-way
    ANOVA without interaction), so sigma2_w only keeps each person's own variation.

    Parameters:
        Y (ndarray): shape (..., n_participants, n_days), no NaN. Leading
            dimensions are independent matrices (e.g. bootstrap resamples).
        remove_day_effect (bool): remove the study-day effect before estimating sigma2_w.

    Returns:
        dict: sigma2_b, sigma2_w, icc, msb and msw (mean squares).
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
    """Spearman-Brown formula: reliability of the mean of k days from the single-day ICC.

    reliability(k) = k * icc / (1 + (k - 1) * icc). Assumes "parallel" days, i.e.
    all days are equally good measurements of the same stable level.

    Parameters:
        icc (float or array): single-day reliability.
        k (int or array): number of days averaged.

    Returns:
        reliability of the k-day mean (same shape as the broadcast inputs).
    """
    k = np.asarray(k, dtype=float)
    return k * icc / (1 + (k - 1) * icc)


def days_required(r, sigma2_w, sigma2_b):
    """Number of days D needed for the D-day mean to correlate `r` with the true mean.

    D = r^2 / (1 - r^2) * sigma2_w / sigma2_b (variance-ratio baseline of the project
    briefing, adapted from Singh et al.).

    Parameters:
        r (float or array): target correlation (e.g. 0.8, 0.9).
        sigma2_w, sigma2_b: within- and between-person variances (variance_components).

    Returns:
        D, a real number (round up to get a number of days).
    """
    r2 = np.asarray(r, dtype=float) ** 2
    return r2 / (1 - r2) * sigma2_w / sigma2_b


def icc_from_split_correlations(k, corr, k_ref):
    """Single-day ICC that best explains observed correlations between disjoint day sets.

    Under Spearman-Brown, the correlation between a k-day estimate and a disjoint
    k_ref-day estimate is sqrt(R(k) * R(k_ref)), where R is the reliability. The ICC
    is found by a grid search that minimises the squared difference with the
    observed correlations (output of random_day_split_correlations).

    Parameters:
        k (array): numbers of estimate days.
        corr (array): observed correlations, one per k.
        k_ref (int): number of days of the disjoint reference.

    Returns:
        float: fitted single-day ICC.
    """
    grid = np.linspace(1e-3, 0.999, 9990)
    pred = np.sqrt(spearman_brown(grid[:, None], np.asarray(k)[None]) * spearman_brown(grid[:, None], k_ref))
    return float(grid[np.argmin(((pred - np.asarray(corr)[None]) ** 2).sum(1))])


# ---------------------------------------------------------------------------
# Resampling of days
# ---------------------------------------------------------------------------

def random_day_split_correlations(N, S, SS, ks, k_ref, n_rep, rng) -> pd.DataFrame:
    """Empirical reliability of k-day estimates, obtained by drawing days at random.

    For each repetition, the days of each participant are shuffled independently.
    In that order, the first k days give the k-day estimate; the k_ref days ranked
    after max(ks) give a reference that shares no day with any estimate; all days
    give a second, overlapping reference. The correlation across participants
    between estimate and reference measures the reliability of k days. Days are
    random, not consecutive, so study-day effects are averaged out.

    Parameters:
        N, S, SS (ndarray): participants x days matrices of daily n, s and ss.
        ks (list[int]): numbers of estimate days (e.g. [1, 2, 3, 5, 7]).
        k_ref (int): number of days of the disjoint reference (max(ks) + k_ref <= 12).
        n_rep (int): number of random repetitions.
        rng (np.random.Generator): random generator, seeded by the caller.

    Returns:
        DataFrame: one row per (rep, k, metric), metric in {"mean", "cv"}, with
        r_disjoint (vs the disjoint reference) and r_full (vs all days).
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
    """List every subset of `days` of each size in `ks`.

    Used to compare all ways of choosing k input days, e.g. consecutive days versus
    days spread over the period.

    Parameters:
        days (iterable of int): candidate days, in increasing order.
        ks (iterable of int): subset sizes.

    Returns:
        DataFrame: one row per subset with k, days (tuple) and consecutive (True if
        the days form a block without holes).
    """
    out = []
    for k in ks:
        for sub in combinations(days, k):
            out.append({"k": k, "days": sub, "consecutive": sub[-1] - sub[0] == k - 1})
    return pd.DataFrame(out)


def lag_correlations(Y: np.ndarray) -> pd.DataFrame:
    """Mean correlation of a daily metric between two days, as a function of their distance.

    For each pair of days, the correlation across participants is computed, then
    averaged over the pairs with the same lag |i - j|. Under the parallel-days model
    behind Spearman-Brown it is constant (= ICC); a decrease with the lag shows slow
    changes within a person, which make days close to the reference more useful.

    Parameters:
        Y (ndarray): participants x days matrix of a daily metric (NaN allowed:
            pairwise-complete observations are used).

    Returns:
        DataFrame: one row per lag with lag, corr and n_pairs (number of day pairs
        averaged; few pairs at long lags, so less precise).
    """
    R = pd.DataFrame(Y).corr().to_numpy()
    d = Y.shape[1]
    return pd.DataFrame([{"lag": lag, "corr": np.mean(np.diag(R, lag)), "n_pairs": d - lag} for lag in range(1, d)])


def subset_category_metrics(est, ref, member, n_draws: int, rng, n_boot: int = 1000) -> dict:
    """Prediction error of one category of day subsets, each participant weighted equally.

    A category is a family of input-day subsets (e.g. "3 consecutive days",
    "no weekend day"); membership can differ between participants because weekdays
    fall on different study days. Errors are first averaged over each participant's
    member subsets, then across participants, so that people with more subsets do
    not dominate. Pearson r needs one value per participant: it is averaged over
    `n_draws` random draws of one member subset per participant.

    Parameters:
        est (ndarray): (n_subsets, n_participants) estimates of the target.
        ref (ndarray): (n_participants,) true target values (days 8-12).
        member (ndarray): (n_subsets, n_participants) boolean membership.
        n_draws (int): number of random draws for Pearson r.
        rng (np.random.Generator): random generator, seeded by the caller.
        n_boot (int): number of participant-bootstrap resamples for the MAE CI.

    Returns:
        dict: n_participants, mae with its 95% CI (mae_lo, mae_hi), rmse, bias
        (est - ref; > 0 = overestimation) and pearson_r.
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
    """Participant indices for the bootstrap: n_boot resamples of n participants with replacement.

    The seed is fixed, so all analyses that use the same n draw the same resamples.

    Parameters:
        n (int): number of participants.
        n_boot (int): number of resamples.
        seed (int): random seed (default config.RANDOM_SEED).

    Returns:
        ndarray: (n_boot, n) matrix of indices.
    """
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation computed along the last axis (one value per row).

    Parameters:
        x, y (ndarray): arrays of the same shape (..., n).

    Returns:
        ndarray: correlations, shape (...).
    """
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))


def _metrics(est: np.ndarray, ref: np.ndarray) -> dict:
    """Error metrics of estimates against true values, computed along the last axis.

    Works on one vector or on stacked arrays (e.g. one row per bootstrap resample).
    RMSE^2 is about bias^2 + sd_err^2: a systematic part, which calibration can
    remove, and a random part.

    Parameters:
        est (ndarray): estimates, shape (..., n_participants).
        ref (ndarray): true values, broadcastable to est.

    Returns:
        dict: mae, rmse, bias (est - ref; > 0 = overestimation), sd_err (SD of the
        errors) and pearson_r (ranking ability, ignores the bias).
    """
    err = est - ref
    with np.errstate(invalid="ignore", divide="ignore"):  
        r = _pearson_rows(est, ref)
    return {"mae": np.abs(err).mean(-1), "rmse": np.sqrt((err ** 2).mean(-1)), "bias": err.mean(-1),
            "sd_err": err.std(-1, ddof=1), "pearson_r": r}


def error_metrics(est, ref, boot_idx: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """Error metrics of one set of estimates, optionally with bootstrap confidence intervals.

    Calls _metrics on the sample, then, if `boot_idx` is given, on all bootstrap
    resamples at once and adds percentile CIs. Using the same `boot_idx` for every
    method evaluates them on the same resamples. est and ref must be in the same
    participant order.

    Parameters:
        est, ref (array-like): estimates and true values, one per participant.
        boot_idx (ndarray, optional): (n_boot, n) indices from bootstrap_indices.
        alpha (float): 1 - confidence level (0.05 for 95% CIs).

    Returns:
        dict: mae, rmse, bias, sd_err, pearson_r and, with boot_idx,
        <metric>_lo and <metric>_hi.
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
    """Colour of each input length k: a blue ramp from light (short) to dark (long).

    Returns:
        dict: k -> RGBA colour.
    """
    cmap = mpl.colormaps["Blues"]
    return dict(zip(ks, cmap(np.linspace(0.35, 1.0, len(ks)))))


def apply_paper_style():
    """Set matplotlib defaults for single-column figures of the two-column report.

    Sets font sizes, line widths, grid, the colour-blind-safe palette (PALETTE) and
    the export settings (300 dpi, editable PDF fonts).
    """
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
    """Save `fig` as figures/<name>.pdf and figures/<name>.png, then close it.

    Returns:
        list[Path]: paths of the saved files.
    """
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = [C.FIGURES_DIR / f"{name}.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def save_table(df: pd.DataFrame, name: str, float_format: str = "%.4g") -> Path:
    """Save `df` as results/stats/<name>.csv.

    Only aggregated results should be saved this way, never participant-level data.

    Returns:
        Path: path of the saved file.
    """
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    path = STATS_DIR / f"{name}.csv"
    df.to_csv(path, index=False, float_format=float_format)
    return path