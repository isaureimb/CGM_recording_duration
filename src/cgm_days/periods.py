"""Mean glucose and CV per period of the day: night, morning, afternoon, evening."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import conga, mage, sd_roc

PERIODS = {"night": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}
PERIOD_MIN_COVERAGE = 0.75
BINS_PER_PERIOD = 24          # 6 h x 4 bins/h (23 or 25 bins on daylight-saving nights)
PERIODS_DIR = C.PROCESSED_DIR / "periods"


def assign_period(time: pd.Series) -> pd.Series:
    """Name of the period of the day of each local timestamp.

    Parameters:
        time (Series): timestamps in Europe/Zurich.

    Returns:
        Series: "night", "morning", "afternoon" or "evening".
    """
    hour = time.dt.hour
    period = pd.Series(pd.NA, index=time.index, dtype="object")
    for name, (start, end) in PERIODS.items():
        period[(hour >= start) & (hour < end)] = name
    return period


def period_day_coverage(cgm: pd.DataFrame) -> pd.DataFrame:
    """Coverage of every (participant, day, period): share of the 24 expected bins present.

    Missing combinations count as 0 bins.

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.

    Returns:
        DataFrame: user_id, day, period, n_bins, coverage and complete
        (coverage >= PERIOD_MIN_COVERAGE).
    """
    df = cgm.assign(period=assign_period(cgm["time"]))
    n = df.groupby(["user_id", "day", "period"]).size().rename("n_bins").reset_index()
    full = pd.MultiIndex.from_product(
        [df["user_id"].unique(), range(1, C.N_DAYS + 1), list(PERIODS)], names=["user_id", "day", "period"])
    n = n.set_index(["user_id", "day", "period"]).reindex(full, fill_value=0).reset_index()
    n["coverage"] = n["n_bins"] / BINS_PER_PERIOD
    n["complete"] = n["coverage"] >= PERIOD_MIN_COVERAGE
    return n


def eligible_participants(cgm: pd.DataFrame) -> dict[str, np.ndarray]:
    """For each period, the participants whose period is complete on all 12 study days.

    Returns:
        dict: period -> sorted array of user_ids.
    """
    cov = period_day_coverage(cgm)
    all_complete = cov.groupby(["period", "user_id"])["complete"].all()
    return {p: np.sort(all_complete.loc[p][all_complete.loc[p]].index.to_numpy()) for p in PERIODS}


def sample_flow(cgm: pd.DataFrame) -> pd.DataFrame:
    """Sample-flow table per period: number of participants and share of complete period-days.

    Aggregated counts only; saved by scripts/06_periods.py.

    Returns:
        DataFrame: one row per period.
    """
    cov = period_day_coverage(cgm)
    eligible = eligible_participants(cgm)
    n_total = cgm["user_id"].nunique()
    rows = []
    for p in PERIODS:
        c = cov[cov["period"] == p]
        rows.append({"period": p, "hours": f"{PERIODS[p][0]:02d}-{PERIODS[p][1]:02d}",
                     "participants_with_12d": n_total,
                     "pct_period_days_complete": 100 * c["complete"].mean(),
                     "eligible_participants": len(eligible[p]),
                     "pct_eligible": 100 * len(eligible[p]) / n_total})
    return pd.DataFrame(rows)


def period_window_features(w: pd.DataFrame) -> dict:
    """CGM features of one participant's readings of one period over the input days.

    Same statistics as features.window_features, without the time-of-day features.
    Bins between the period's days stay missing, so lag-based metrics do not jump
    from one day to the next.

    Parameters:
        w (DataFrame): readings of one participant, one period and the input days.

    Returns:
        dict: feature name -> value.
    """
    g = w["glucose"]
    grid = pd.date_range(w["time"].min(), w["time"].max(), freq=C.BIN)
    regular = w.set_index("time")["glucose"].reindex(grid)  # gaps between days stay NaN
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
        "pct_below_3_9": 100 * (g < 3.9).mean(),
        "pct_above_7_8": 100 * (g > 7.8).mean(),
        "pct_above_10": 100 * (g > 10.0).mean(),
        "conga1": conga(regular, 1),
        "sd_roc": sd_roc(regular),
        "mage": mage(regular),
        "mean_daily_sd": daily["std"].mean(),
        "sd_daily_mean": daily["mean"].std() if n_days > 1 else np.nan,
        "coverage": len(g) / (n_days * BINS_PER_PERIOD),
        "frac_weekend": (w.groupby("day")["time"].first().dt.dayofweek >= 5).mean(),
    }


def build_period_features(cgm: pd.DataFrame, period: str, k: int, user_ids: np.ndarray) -> pd.DataFrame:
    """Feature table of `period` over the k input days ending on day 7 (gap 0).

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.
        period (str): period name.
        k (int): number of input days.
        user_ids (ndarray): eligible participants of the period.

    Returns:
        DataFrame: one row per participant, indexed by user_id.
    """
    df = cgm[cgm["user_id"].isin(user_ids) & cgm["day"].isin(C.input_days(k, 0))]
    df = df[assign_period(df["time"]) == period]
    rows = {uid: period_window_features(grp) for uid, grp in df.groupby("user_id", sort=True)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("user_id")


def build_period_targets(cgm: pd.DataFrame, period: str, user_ids: np.ndarray) -> pd.DataFrame:
    """Targets of `period`: mean glucose and CV pooled over its readings on days 8-12.

    Returns:
        DataFrame: ref_mean and ref_cv, indexed by user_id.
    """
    df = cgm[cgm["user_id"].isin(user_ids) & cgm["day"].isin(C.REF_DAYS)]
    ref = df[assign_period(df["time"]) == period].groupby("user_id")["glucose"].agg(["mean", "std"])
    return pd.DataFrame({"ref_mean": ref["mean"], "ref_cv": 100 * ref["std"] / ref["mean"]})


def build_period_table(cgm: pd.DataFrame, period: str, k: int, user_ids: np.ndarray,
                       day_features: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Participant table for (period, k): period features, optional whole-day features and targets.

    Feature columns that are entirely missing for this window (e.g. between-day
    features at k = 1) are dropped. Whole-day features are prefixed 'allday_'.

    Parameters:
        cgm (DataFrame): output of data.build_cgm_window.
        period (str): period name.
        k (int): number of input days.
        user_ids (ndarray): eligible participants of the period.
        day_features (DataFrame, optional): whole-day features of the same window
            (features.load_features(k, 0)).

    Returns:
        tuple: (table indexed by user_id, period feature columns, whole-day feature columns).
    """
    feats = build_period_features(cgm, period, k, user_ids)
    period_cols = [c for c in feats.columns if feats[c].notna().any()]
    table = feats[period_cols]
    day_cols: list[str] = []
    if day_features is not None:
        day = day_features.set_index("user_id").add_prefix("allday_")
        day_cols = [c for c in day.columns if day[c].notna().any()]
        table = table.join(day[day_cols], how="left")
    table = table.join(build_period_targets(cgm, period, user_ids), how="inner")
    return table.sort_index(), period_cols, day_cols