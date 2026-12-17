"""Load and clean the raw CGM data and extract each participant's 12-day window."""

import numpy as np
import pandas as pd

from . import config as C


def load_raw_glucose() -> pd.DataFrame:
    """Read the raw glucose readings from glucose.csv (in config.RAW_DIR).

    Columns: read_at (timestamp), user_id (participant key) and val (glucose in
    mmol/L). Timestamps are stored in UTC and parsed with the ISO8601 format,
    because readings taken exactly at midnight are stored as a bare date
    ("2018-11-27"). Rows are sorted by participant and time, which
    clean_readings and bin_readings rely on.

    Returns:
        DataFrame: one row per raw reading, read_at as a UTC-aware timestamp.
    """
    C.ensure_raw_data()
    g = pd.read_csv(C.GLUCOSE_CSV)
    g["read_at"] = pd.to_datetime(g["read_at"], format="ISO8601", utc=True)
    return g.sort_values(["user_id", "read_at"]).reset_index(drop=True)


def load_metadata() -> pd.DataFrame:
    """Read metadata.csv (in config.RAW_DIR): one row per participant.

    Contains the participant id (joined to glucose user_id), the cohort and the
    questionnaire fields. It holds sensitive information (birth date, etc.):
    only derived covariates are kept, in build_participants.

    Returns:
        DataFrame: the raw metadata table.
    """
    C.ensure_raw_data()
    return pd.read_csv(C.METADATA_CSV)


def clean_readings(g: pd.DataFrame) -> pd.DataFrame:
    """Remove readings outside the sensor range and flat-line artefacts.

    A reading is dropped if its value is outside config.GLUCOSE_RANGE, or if it
    belongs to a run of at least config.FLAT_RUN_MIN (12, about 3 h) identical
    consecutive values of the same participant: real glucose is never constant to
    0.01 mmol/L for hours. Dropped readings become missing bins, they are not filled.

    Parameters:
        g (DataFrame): raw readings sorted by user_id and read_at
            (output of load_raw_glucose).

    Returns:
        DataFrame: the rows of `g` that are kept.
    """
    lo, hi = C.GLUCOSE_RANGE
    new_run = (g["val"] != g["val"].shift()) | (g["user_id"] != g["user_id"].shift())
    run_length = g.groupby(new_run.cumsum())["val"].transform("size")
    keep = g["val"].between(lo, hi) & (run_length < C.FLAT_RUN_MIN)
    return g[keep]


def bin_readings(g: pd.DataFrame) -> pd.DataFrame:
    """Put the readings on a regular 15-min grid and convert the times to Swiss local time.

    Bins are built on the UTC grid, so daylight-saving changes cause no ambiguity.
    Because the sensor interval jitters (e.g. 16 min then 14 min), two readings can
    fall into the same bin and leave the next one empty: a reading that arrives at
    least config.BIN_SHIFT_MIN (10 min) after the previous one in the same bin is
    moved to the next bin. Readings that remain together (e.g. two overlapping
    sensors) are averaged.

    Parameters:
        g (DataFrame): cleaned readings sorted by user_id and read_at
            (output of clean_readings).

    Returns:
        DataFrame: columns user_id, time (bin start, Europe/Zurich) and glucose,
        one row per filled bin.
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
    """Calendar date in local time, as a timestamp at midnight without time zone.

    The time zone is removed while keeping the local clock time, then the time is
    set to 00:00. Used to define days in Swiss local time.

    Parameters:
        time (Series): time-zone-aware timestamps (Europe/Zurich).

    Returns:
        Series: local dates as naive midnight timestamps.
    """
    return time.dt.tz_localize(None).dt.normalize()


def first_complete_run(binned: pd.DataFrame, n_days: int = C.N_DAYS) -> pd.DataFrame:
    """Find, for each participant, the first date of a run of `n_days` consecutive complete days.

    A day is complete when at least config.MIN_BIN_COVERAGE (75%) of its
    config.BINS_PER_DAY (96) bins contain a reading. Participants without such a
    run do not appear in the output: this is the eligibility rule of the study.

    Parameters:
        binned (DataFrame): output of bin_readings.
        n_days (int): required number of consecutive complete days (default 12).

    Returns:
        DataFrame: columns user_id and start (local date of study day 1), one row per
        eligible participant.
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
    """Build the analysis CGM table: 12 complete days for each eligible Cohort B participant.

    Reads glucose.csv and metadata.csv, keeps Cohort B, applies clean_readings and
    bin_readings, then keeps the first run of 12 complete days (first_complete_run)
    and numbers its days 1 to 12. Readings outside this run are dropped.
    scripts/01_prepare_data.py saves the result to config.CGM_PARQUET.

    Returns:
        DataFrame: long table with columns user_id, time (Europe/Zurich), glucose
        (mmol/L) and day (1-12), sorted by participant and time.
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
    """Build the participant-level covariates of the eligible sample (one row per participant).

    Reads metadata.csv and derives age at the start of the window (from birthdate),
    BMI (weight / height^2), sex (is_female), waist-to-hip ratio and the weekday of
    day 1; a few questionnaire fields are kept as they are. The raw birth date is not
    returned. scripts/01_prepare_data.py saves the result to config.PARTICIPANTS_PARQUET.

    Parameters:
        cgm (DataFrame): output of build_cgm_window; defines the eligible
            participants and the first day of each window.

    Returns:
        DataFrame: one row per participant with the columns listed in `keep`.
        window_start is a date: it must not appear in published outputs.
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
    """Assign participants to the outer test folds of a repeated K-fold cross-validation.

    For each of `n_repeats` repeats, participants are shuffled with a fixed seed and
    split into `n_folds` folds, so each participant is in exactly one test fold per
    repeat. scripts/01_prepare_data.py saves this table once to
    config.SPLITS_PARQUET, and every analysis uses it: all methods are compared on
    identical participant splits. Hyper-parameters are tuned by an inner CV inside
    each outer training set (see models.py).

    Parameters:
        user_ids (array): ids of the eligible participants.
        n_folds (int): number of folds per repeat (default 5).
        n_repeats (int): number of repeats (default 5).
        seed (int): random seed (default config.RANDOM_SEED).

    Returns:
        DataFrame: columns user_id, repeat and fold.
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
    """Read the 12-day CGM table (config.CGM_PARQUET) written by scripts/01_prepare_data.py.

    Returns:
        DataFrame: output of build_cgm_window.
    """
    return pd.read_parquet(C.CGM_PARQUET)


def load_participants() -> pd.DataFrame:
    """Read the covariate table (config.PARTICIPANTS_PARQUET) written by scripts/01_prepare_data.py.

    Returns:
        DataFrame: output of build_participants.
    """
    return pd.read_parquet(C.PARTICIPANTS_PARQUET)


def load_splits() -> pd.DataFrame:
    """Read the frozen outer splits (config.SPLITS_PARQUET) written by scripts/01_prepare_data.py.

    Returns:
        DataFrame: output of make_splits.
    """
    return pd.read_parquet(C.SPLITS_PARQUET)