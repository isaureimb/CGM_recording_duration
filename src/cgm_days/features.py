"""Glycemic features of an input window, and reference-period targets.

CONGA, MAGE and SD of rate of change follow the definitions of the R package
iglu (Broll et al., 2021)
"""

import numpy as np
import pandas as pd

from . import config as C

STEP_MIN = 15
NIGHT_HOURS = (0, 6)          # 00:00-06:00
FASTING_HOURS = (4, 6)        # pre-breakfast proxy: no meal timestamps are available
MAX_INTERP_GAP = 4            # bins (1 h) interpolated before computing MAGE


def _regular(series: pd.Series) -> pd.Series:
    """Reindex a time-indexed glucose series onto a complete 15-min grid (NaN = missing)."""
    grid = pd.date_range(series.index.min(), series.index.max(), freq=C.BIN)
    return series.reindex(grid)


def conga(x: pd.Series, hours: int = 1) -> float:
    """SD of differences between readings `hours` apart (CONGA_n)."""
    lag = hours * 60 // STEP_MIN
    d = (x - x.shift(lag)).dropna()
    return float(d.std()) if len(d) > 1 else np.nan


def sd_roc(x: pd.Series) -> float:
    """SD of the rate of change between consecutive readings, in mmol/L/min."""
    d = (x.diff() / STEP_MIN).dropna()
    return float(d.std()) if len(d) > 1 else np.nan


def _excursion_amplitudes(glucose_val: np.ndarray, threshold: float) -> list[float]:
    """Amplitudes of the glucose excursions larger than `threshold` (helper for MAGE).

    By construction every returned amplitude is larger than `threshold`.
    For MAGE, `threshold` is usually 1 SD of the participant's glucose, and
    MAGE is the mean of the returned amplitudes.

    Returns:
        list: Absolute amplitudes of the excursions, in the order they occur.
    """
    amps = []
    lo_i = hi_i = 0
    direction = 0  # +1 rising, -1 falling, 0 undetermined
    ext = cand = glucose_val[0]
    for i, v in enumerate(glucose_val[1:], start=1):
        if direction == 0:
            if v > glucose_val[hi_i]:
                hi_i = i
            if v < glucose_val[lo_i]:
                lo_i = i
            if glucose_val[hi_i] - glucose_val[lo_i] > threshold:
                direction = 1 if hi_i > lo_i else -1
                ext, cand = (glucose_val[lo_i], glucose_val[hi_i]) if direction == 1 else (glucose_val[hi_i], glucose_val[lo_i])
        elif direction == 1:
            if v > cand:
                cand = v
            elif cand - v > threshold:
                amps.append(cand - ext)
                ext, cand, direction = cand, v, -1
        else:
            if v < cand:
                cand = v
            elif v - cand > threshold:
                amps.append(ext - cand)
                ext, cand, direction = cand, v, 1
    if direction != 0 and abs(cand - ext) > threshold:
        amps.append(abs(cand - ext))
    return amps


def mage(x: pd.Series) -> float:
    """Mean amplitude of glycaemic excursions larger than one SD (rises and falls averaged)."""
    sd = x.std()
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    filled = x.interpolate(limit=MAX_INTERP_GAP, limit_area="inside")
    segment = filled.isna().cumsum()
    amps = []
    for _, seg in filled.dropna().groupby(segment[filled.notna()]):
        if len(seg) > 2:
            amps += _excursion_amplitudes(seg.to_numpy(), sd)
    return float(np.mean(amps)) if amps else 0.0


def modd(x: pd.Series) -> float:
    """Mean of daily differences: mean |g(t) - g(t - 24 h)|."""
    d = (x - x.shift(C.BINS_PER_DAY)).abs().dropna()
    return float(d.mean()) if len(d) else np.nan


def window_features(w: pd.DataFrame) -> dict:
    """Summary features of one participant's input window (the k days used to predict).

    Computes about 30 CGM features in five groups:
      - distribution: mean, median, SD, CV, min/max, quantiles, IQR;
      - time of day: night, daytime and early-morning fasting levels;
      - time in ranges: % of readings below / above clinical thresholds;
      - glycaemic variability (iglu-style): CONGA1, SD of rate of change, MAGE,
        within-day SD, between-day SD, MODD;
      - data quality / calendar: coverage, fraction of weekend days.

    Returns:
        dict: Feature name -> value. One dict per (participant, window)
    """
    g = w["glucose"]
    hour = w["time"].dt.hour
    night = g[(hour >= NIGHT_HOURS[0]) & (hour < NIGHT_HOURS[1])]
    daytime = g[hour >= NIGHT_HOURS[1]]
    fasting = g[(hour >= FASTING_HOURS[0]) & (hour < FASTING_HOURS[1])]
    regular = _regular(w.set_index("time")["glucose"])
    daily = w.groupby("day")["glucose"].agg(["mean", "std"])
    n_days = w["day"].nunique()
    q = g.quantile([0.05, 0.10, 0.25, 0.75, 0.90, 0.95])
    mean, sd = g.mean(), g.std()
    return {
        "mean": mean,
        "median": g.median(),
        "sd": sd,
        "cv": 100 * sd / mean,
        "min": g.min(),
        "max": g.max(),
        "q05": q[0.05], "q10": q[0.10], "q25": q[0.25], "q75": q[0.75], "q90": q[0.90], "q95": q[0.95],
        "iqr": q[0.75] - q[0.25],
        "night_mean": night.mean(),
        "night_sd": night.std(),
        "day_mean": daytime.mean(),
        "day_sd": daytime.std(),
        "fasting_mean": fasting.mean(),
        "pct_below_3_9": 100 * (g < 3.9).mean(),
        "pct_above_7_8": 100 * (g > 7.8).mean(),
        "pct_above_10": 100 * (g > 10.0).mean(),
        "conga1": conga(regular, 1),
        "sd_roc": sd_roc(regular),
        "mage": mage(regular),
        "mean_daily_sd": daily["std"].mean(),
        # Between-day features are undefined for single-day windows.
        "sd_daily_mean": daily["mean"].std() if n_days > 1 else np.nan,
        "modd": modd(regular) if n_days > 1 else np.nan,
        "coverage": len(g) / (n_days * C.BINS_PER_DAY),
        "frac_weekend": (w.groupby("day")["time"].first().dt.dayofweek >= 5).mean(),
    }


def build_features(cgm: pd.DataFrame, k: int, gap: int = 0) -> pd.DataFrame:
    """Build the feature table (X) for one input window: one row per participant.

    Parameters:
        cgm : DataFrame: Output of 'build_cgm_window': columns user_id, day (1..12), time, glucose.
        k : int: Number of input days (one of C.INPUT_LENGTHS: 1, 2, 3, 5, 7).
        gap : int: Number of days skipped between the end of the input window and day 8.

    Returns:
        DataFrame: One row per participant: a user_id column followed by the features returned by 'window_features'. 
    """
    w = cgm[cgm["day"].isin(C.input_days(k, gap))]
    rows = {uid: window_features(grp) for uid, grp in w.groupby("user_id", sort=True)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("user_id").reset_index()


def build_targets(cgm: pd.DataFrame) -> pd.DataFrame:
    """Build the targets (y): mean glucose and CV over the reference period (days 8-12).

    Parameters:
        cgm : DataFrame: Output of 'build_cgm_window'.

    Returns:
        DataFrame: One row per participant with columns user_id, ref_mean (mmol/L) and
        ref_cv (%, = 100 * SD / mean).
    """
    ref = cgm[cgm["day"].isin(C.REF_DAYS)].groupby("user_id")["glucose"].agg(["mean", "std"])
    out = pd.DataFrame({"ref_mean": ref["mean"], "ref_cv": 100 * ref["std"] / ref["mean"]})
    return out.reset_index()


def feature_path(k: int, gap: int):
    return C.PROCESSED_DIR / "features" / f"features_k{k}_g{gap}.parquet"


def load_features(k: int, gap: int = 0) -> pd.DataFrame:
    """Cached feature table for window (k, gap); run scripts/01_prepare_data.py first."""
    return pd.read_parquet(feature_path(k, gap))


def load_targets() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED_DIR / "targets.parquet")
