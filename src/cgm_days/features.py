"""CGM features of the input window (X) and reference-period targets (y)."""

import numpy as np
import pandas as pd

from . import config as C

STEP_MIN = 15
NIGHT_HOURS = (0, 6)          # 00:00-06:00
FASTING_HOURS = (4, 6)        # pre-breakfast proxy: no meal timestamps are available
MAX_INTERP_GAP = 4            # bins (1 h) interpolated before computing MAGE


def _regular(series: pd.Series) -> pd.Series:
    """Put a glucose series on a complete 15-min time grid, with NaN for missing bins.

    Lag-based metrics (CONGA, rate of change, MODD) need this, so that a fixed number
    of steps always corresponds to the same time difference.

    Parameters:
        series (Series): glucose indexed by time.

    Returns:
        Series: glucose on the regular grid between the first and last reading.
    """
    grid = pd.date_range(series.index.min(), series.index.max(), freq=C.BIN)
    return series.reindex(grid)


def conga(x: pd.Series, hours: int = 1) -> float:
    """CONGA_n: SD of the differences between readings `hours` apart.

    Measures how much glucose changes over a fixed time interval. Pairs with a
    missing value are ignored.

    Parameters:
        x (Series): glucose on a regular 15-min grid (output of _regular).
        hours (int): time difference in hours (1 for CONGA1).

    Returns:
        float: CONGA_n in mmol/L, NaN if fewer than two differences are available.
    """
    lag = hours * 60 // STEP_MIN
    d = (x - x.shift(lag)).dropna()
    return float(d.std()) if len(d) > 1 else np.nan


def sd_roc(x: pd.Series) -> float:
    """SD of the rate of change between consecutive readings, in mmol/L/min.

    Parameters:
        x (Series): glucose on a regular 15-min grid (output of _regular).

    Returns:
        float: SD of the rate of change, NaN if fewer than two values are available.
    """
    d = (x.diff() / STEP_MIN).dropna()
    return float(d.std()) if len(d) > 1 else np.nan


def _excursion_amplitudes(glucose_val: np.ndarray, threshold: float) -> list[float]:
    """Amplitudes of the glucose excursions larger than `threshold` (helper for mage).

    The series is scanned once to find its peaks and nadirs. A peak (or nadir) is
    only confirmed when glucose has moved back by more than `threshold` in the
    opposite direction, so smaller oscillations are ignored. Each confirmed rise or
    fall is one excursion; the last, unconfirmed one is also kept if it is larger
    than `threshold`.

    Parameters:
        glucose_val (ndarray): glucose values in time order, without NaN.
        threshold (float): minimum swing to count as an excursion (1 SD for MAGE).

    Returns:
        list[float]: absolute amplitudes of the excursions, in time order.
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
    """MAGE: mean amplitude of the glucose excursions larger than one SD.

    Gaps of at most MAX_INTERP_GAP bins (1 h) are linearly interpolated; longer gaps
    split the series into segments that are processed separately by
    _excursion_amplitudes. Rises and falls are averaged together.

    Parameters:
        x (Series): glucose on a regular 15-min grid (output of _regular).

    Returns:
        float: MAGE in mmol/L; 0 if no excursion exceeds 1 SD; NaN if the SD is 0
        or undefined.
    """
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
    """MODD: mean absolute difference between readings taken at the same time on consecutive days.

    Measures day-to-day variability; it needs at least two days.

    Parameters:
        x (Series): glucose on a regular 15-min grid (output of _regular).

    Returns:
        float: MODD in mmol/L, NaN if no pair of readings 24 h apart exists.
    """
    d = (x - x.shift(C.BINS_PER_DAY)).abs().dropna()
    return float(d.mean()) if len(d) else np.nan


def window_features(w: pd.DataFrame) -> dict:
    """Compute the CGM features of one participant's input window.

    About 30 features in five groups: distribution (mean, median, SD, CV, min, max,
    quantiles, IQR); time of day (night 00-06 h, daytime, early-morning "fasting"
    proxy 04-06 h); time in ranges (% below 3.9, above 7.8 and above 10 mmol/L);
    variability (CONGA1, SD of rate of change, MAGE, within-day SD, between-day SD,
    MODD); data quality and calendar (coverage, share of weekend days).
    Between-day features are NaN for one-day windows; the models impute them.
    Time windows are clock windows, not observed meals or sleep.

    Parameters:
        w (DataFrame): readings of one participant restricted to the input days,
            with columns day, time (Europe/Zurich) and glucose.

    Returns:
        dict: feature name -> value.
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
    """Build the feature table (X) of one input window: one row per participant.

    Keeps the readings of the input days of the window (config.input_days(k, gap))
    and applies window_features to each participant.
    scripts/01_prepare_data.py saves the result to feature_path(k, gap).

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.
        k (int): number of input days (one of config.INPUT_LENGTHS).
        gap (int): number of days left out between the input window and day 8.

    Returns:
        DataFrame: a user_id column (linkage key, not a predictor) followed by the
        features, sorted by user_id.
    """
    w = cgm[cgm["day"].isin(C.input_days(k, gap))]
    rows = {uid: window_features(grp) for uid, grp in w.groupby("user_id", sort=True)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("user_id").reset_index()


def build_targets(cgm: pd.DataFrame) -> pd.DataFrame:
    """Build the targets (y): mean glucose and CV over the reference period (days 8-12).

    Both are computed on all readings of the five reference days pooled together,
    so the CV includes within-day and between-day variability. CV = 100 * SD / mean.
    scripts/01_prepare_data.py saves the result to data/processed/targets.parquet.

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.

    Returns:
        DataFrame: columns user_id, ref_mean (mmol/L) and ref_cv (%).
    """
    ref = cgm[cgm["day"].isin(C.REF_DAYS)].groupby("user_id")["glucose"].agg(["mean", "std"])
    out = pd.DataFrame({"ref_mean": ref["mean"], "ref_cv": 100 * ref["std"] / ref["mean"]})
    return out.reset_index()


def feature_path(k: int, gap: int):
    """Path of the cached feature table of window (k, gap).

    Returns:
        Path: data/processed/features/features_k{k}_g{gap}.parquet.
    """
    return C.PROCESSED_DIR / "features" / f"features_k{k}_g{gap}.parquet"


def load_features(k: int, gap: int = 0) -> pd.DataFrame:
    """Read the cached feature table of window (k, gap) (see feature_path).

    The file is written by scripts/01_prepare_data.py, which must be run first.

    Returns:
        DataFrame: output of build_features.
    """
    return pd.read_parquet(feature_path(k, gap))


def load_targets() -> pd.DataFrame:
    """Read the targets from data/processed/targets.parquet (written by scripts/01_prepare_data.py).

    Returns:
        DataFrame: output of build_targets.
    """
    return pd.read_parquet(C.PROCESSED_DIR / "targets.parquet")