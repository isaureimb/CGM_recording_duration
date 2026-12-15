"""Load raw CGM data, clean it and extract the 12-day analysis window per participant."""

import numpy as np
import pandas as pd

from . import config as C


def load_raw_glucose() -> pd.DataFrame:
    """Raw readings with UTC timestamps.

    Midnight readings are stored as bare dates ("2018-11-27"), hence ISO8601 parsing.
    """
    g = pd.read_csv(C.GLUCOSE_CSV)
    g["read_at"] = pd.to_datetime(g["read_at"], format="ISO8601", utc=True)
    return g.sort_values(["user_id", "read_at"]).reset_index(drop=True)


def load_metadata() -> pd.DataFrame:
    return pd.read_csv(C.METADATA_CSV)


def clean_readings(g: pd.DataFrame) -> pd.DataFrame:
    """Drop values outside the sensor range and flat-line artefacts.

    Runs of >= FLAT_RUN_MIN identical consecutive readings (3-5 h constant to
    0.01 mmol/L) are not physiological and are treated as missing.
    """
    lo, hi = C.GLUCOSE_RANGE
    new_run = (g["val"] != g["val"].shift()) | (g["user_id"] != g["user_id"].shift())
    run_length = g.groupby(new_run.cumsum())["val"].transform("size")
    keep = g["val"].between(lo, hi) & (run_length < C.FLAT_RUN_MIN)
    return g[keep]


def bin_readings(g: pd.DataFrame) -> pd.DataFrame:
    """Assign readings to 15-min bins and convert bin times to Swiss local time.

    Bins are built on the UTC grid (no daylight-saving ambiguity). Readings
    whose interval jitters (e.g. 16 min then 14 min) can land in the same bin
    and leave the next one empty, so a reading arriving >= BIN_SHIFT_MIN after
    the previous one in an occupied bin moves to the next bin. Readings closer
    than that (overlapping sensors) are averaged.
    """
    g = g.assign(bin=g["read_at"].dt.floor(C.BIN))
    same_user = g["user_id"] == g["user_id"].shift()
    same_bin = g["bin"] == g["bin"].shift()
    late = (g["read_at"] - g["read_at"].shift()).dt.total_seconds() >= C.BIN_SHIFT_MIN * 60
    g.loc[same_user & same_bin & late, "bin"] += pd.Timedelta(C.BIN)
    b = g.groupby(["user_id", "bin"], as_index=False)["val"].mean()
    b["time"] = b["bin"].dt.tz_convert(C.TIMEZONE)
    return b.drop(columns="bin").rename(columns={"val": "glucose"})[["user_id", "time", "glucose"]]


def local_date(time: pd.Series) -> pd.Series:
    """Calendar date in local time, as a naive midnight timestamp."""
    return time.dt.tz_localize(None).dt.normalize()


def first_complete_run(binned: pd.DataFrame, n_days: int = C.N_DAYS) -> pd.DataFrame:
    """Find, for each participant, the start of the first run of `n_days` consecutive complete days.

    A day is "complete" when at least MIN_BIN_COVERAGE (75%) of its BINS_PER_DAY (96)
    15-min bins contain a reading. 

    Returns:
        DataFrame: Columns user_id and start, one row per eligible participant.
    """
    binned = binned.assign(date=local_date(binned["time"]))
    n_bins = binned.groupby(["user_id", "date"]).size()
    complete = n_bins[n_bins >= C.MIN_BIN_COVERAGE * C.BINS_PER_DAY].reset_index()[["user_id", "date"]]
    complete = complete.sort_values(["user_id", "date"])
    run_id = (complete.groupby("user_id")["date"].diff().dt.days != 1).cumsum()
    runs = complete.groupby(["user_id", run_id])["date"].agg(start="min", length="size").reset_index()
    runs = runs[runs["length"] >= n_days]
    return runs.groupby("user_id", as_index=False)["start"].min()


def build_cgm_window() -> pd.DataFrame:
    """Build the analysis CGM table: 12 complete days per eligible cohort B participant.

    Returns:
        DataFrame: Long table with columns user_id, time, glucose and day
    """
    meta = load_metadata()
    ids = meta.loc[meta["cohort"] == C.COHORT, "id"]
    g = load_raw_glucose()
    g = clean_readings(g[g["user_id"].isin(ids)])
    binned = bin_readings(g)
    starts = first_complete_run(binned)
    df = binned.merge(starts, on="user_id")
    df["day"] = (local_date(df["time"]) - df["start"]).dt.days + 1
    df = df[(df["day"] >= 1) & (df["day"] <= C.N_DAYS)].drop(columns="start")
    return df.sort_values(["user_id", "time"]).reset_index(drop=True)


def build_participants(cgm: pd.DataFrame) -> pd.DataFrame:
    """Build participant-level covariates for the eligible sample.

    Derives age, BMI, sex, waist-to-hip ratio and the weekday of day 1 from the
    metadata. 

    Returns:
        DataFrame: One row per eligible participant with the columns listed in `keep`
    """
    meta = load_metadata().rename(columns={"id": "user_id"})
    meta = meta[meta["user_id"].isin(cgm["user_id"].unique())].copy()
    first_day = local_date(cgm.groupby("user_id")["time"].min()).rename("window_start")
    meta = meta.merge(first_day, left_on="user_id", right_index=True)
    birth = pd.to_datetime(meta["birthdate"], errors="coerce")
    meta["age"] = (meta["window_start"] - birth).dt.days / 365.25
    meta["bmi"] = meta["weight"] / (meta["height"] / 100) ** 2
    meta["is_female"] = (meta["gender"] == "female").astype(float)
    meta["waist_hip_ratio"] = meta["waist"] / meta["hip"]
    meta["window_start_weekday"] = meta["window_start"].dt.dayofweek
    keep = ["user_id", "window_start", "window_start_weekday", "age", "is_female", "bmi", "waist",
            "waist_hip_ratio", "smoking", "health_state", "stress_level", "screen_hours", "activity_duration",
            "is_employed", "diagnosed_diseases"]
    return meta[keep].sort_values("user_id").reset_index(drop=True)


def make_splits(user_ids: np.ndarray, n_folds: int = C.N_FOLDS, n_repeats: int = C.N_REPEATS,
                seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """Repeated K-fold assignment of participants to outer test folds.

    Every analysis uses this one frozen table, so all methods are compared on
    identical participant splits. Within each outer training set, models tune
    hyper-parameters with an inner participant-level CV.
    """
    rng = np.random.default_rng(seed)
    user_ids = np.sort(np.asarray(user_ids))
    rows = []
    for r in range(n_repeats):
        perm = rng.permutation(user_ids)
        folds = np.arange(len(perm)) % n_folds
        rows.append(pd.DataFrame({"user_id": perm, "repeat": r, "fold": folds}))
    return pd.concat(rows).sort_values(["repeat", "user_id"]).reset_index(drop=True)


def load_cgm() -> pd.DataFrame:
    return pd.read_parquet(C.CGM_PARQUET)


def load_participants() -> pd.DataFrame:
    return pd.read_parquet(C.PARTICIPANTS_PARQUET)


def load_splits() -> pd.DataFrame:
    return pd.read_parquet(C.SPLITS_PARQUET)
