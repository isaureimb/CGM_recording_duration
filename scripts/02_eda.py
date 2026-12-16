"""Exploratory data analysis: sample flow, participant table, targets, per-day drift, coverage.

Outputs (results/stats/, figures/stats_*):
- sample_flow.csv                 participants retained at each selection step
- participant_characteristics.csv cohort description (Table 1)
- targets_summary.csv             distribution of reference-period targets
- by_study_day.csv                population mean (95% CI) of daily metrics per study day
- coverage_by_study_day.csv       15-min bin coverage per study day
- hourly_by_study_day.csv         mean glucose per study day x hour of day
- stats_targets.{pdf,png}         histograms of reference mean glucose and CV
- stats_daily_drift.{pdf,png}     daily mean, nocturnal mean and CV across study days
- stats_hourly_heatmap.{pdf,png}  deviation of hourly glucose from its 12-day mean, per study day

Usage: uv run python scripts/02_eda.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import stats as S
from src.cgm_days.data import (bin_readings, clean_readings, first_complete_run, load_cgm, load_metadata,
                           load_participants, load_raw_glucose, local_date)
from src.cgm_days.features import load_targets


def sample_flow() -> pd.DataFrame:
    """
    Count the cohort B participants remaining at each selection step, by recomputing the pipeline from
    the raw glucose data. Note that the "n" column mixes participant counts, the number of readings
    removed by cleaning, and two medians of days.
    """
    meta = load_metadata()
    ids = meta.loc[meta["cohort"] == C.COHORT, "id"]
    g = load_raw_glucose()
    g = g[g["user_id"].isin(ids)]
    n_raw = len(g)
    g = clean_readings(g)
    binned = bin_readings(g).assign(date=lambda x: local_date(x["time"]))
    n_bins = binned.groupby(["user_id", "date"]).size()
    complete = n_bins[n_bins >= C.MIN_BIN_COVERAGE * C.BINS_PER_DAY]
    n_complete = complete.groupby("user_id").size()
    steps = [
        ("cohort B participants (metadata)", len(ids)),
        ("with any CGM reading", g["user_id"].nunique()),
        ("readings removed (outside 2.2-27.8 mmol/L or flat-line runs)", n_raw - len(g)),
        (f">= {C.N_DAYS} complete days (>= {C.MIN_BIN_COVERAGE:.0%} of bins), any order", int((n_complete >= C.N_DAYS).sum())),
        (f">= {C.N_DAYS} consecutive complete days (analysis sample)", len(first_complete_run(binned))),
    ]
    wear = n_bins.groupby("user_id").size()
    steps += [("median calendar days with any CGM data (participants with CGM)", float(wear.median())),
              ("median complete days (participants with CGM)", float(n_complete.reindex(wear.index, fill_value=0).median()))]
    return pd.DataFrame(steps, columns=["step", "n"])


def _describe_continuous(x: pd.Series) -> dict:
    """
    Return the summary statistics of one numeric variable (count, mean, SD, median, quartiles, min and
    max), ignoring missing values.
    """
    x = x.dropna()
    return {"n": len(x), "mean": x.mean(), "sd": x.std(), "median": x.median(),
            "q25": x.quantile(0.25), "q75": x.quantile(0.75), "min": x.min(), "max": x.max()}


def participant_characteristics(p: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """
    Build the cohort description (Table 1) from the covariates p and the targets t. Numeric variables
    are summarised by their mean, SD, median and IQR, and categorical variables by counts and
    percentages. BMI class, diabetes status and window start are derived here.
    """
    p = p.merge(t, on="user_id")
    rows = []
    continuous = {"age [y]": "age", "BMI [kg/m2]": "bmi", "waist [cm]": "waist", "waist-hip ratio": "waist_hip_ratio",
                  "ref. mean glucose [mmol/L]": "ref_mean", "ref. glucose CV [%]": "ref_cv"}
    for label, col in continuous.items():
        rows.append({"variable": label, "level": "", **_describe_continuous(p[col])})
    n = len(p)
    diseases = p["diagnosed_diseases"].fillna("")
    categorical = {
        "sex": p["is_female"].map({1.0: "female", 0.0: "male"}),
        "BMI class": pd.cut(p["bmi"], [0, 18.5, 25, 30, np.inf], right=False,
                            labels=["<18.5", "18.5-25", "25-30", ">=30"]).astype(str),
        "smoking": p["smoking"], "self-rated health": p["health_state"],
        "employed": p["is_employed"].astype(str),
        "reported diabetes (type 1/2)": diseases.str.contains("type_one_diabetes|type_two_diabetes").map({True: "yes", False: "no"}),
        "window start year": p["window_start"].dt.year.astype(str),
        "window start weekday": p["window_start"].dt.day_name(),
    }
    for label, s in categorical.items():
        for level, cnt in s.value_counts().sort_index().items():
            rows.append({"variable": label, "level": level, "n": cnt, "pct": 100 * cnt / n})
    return pd.DataFrame(rows)


def by_study_day(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Average the daily metrics over participants for each study day, with a normal-approximation 95% CI
    (1.96 x standard error). Also report the fraction of participants for whom that study day falls on a
    weekend.
    """
    metrics = ["mean", "night_mean", "cv", "sd", "coverage"]
    g = daily.groupby("day")[metrics]
    out = g.mean().add_suffix("_avg").join(g.sem().mul(1.96).add_suffix("_ci95"))
    out["frac_weekend"] = daily.groupby("day")["weekend"].mean()
    return out.reset_index()


def coverage_table(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Describe the distribution of daily data coverage across participants for each study day, including
    the 5th percentile and the median.
    """
    return daily.groupby("day")["coverage"].describe(percentiles=[0.05, 0.5]).reset_index()


def plot_targets(t: pd.DataFrame):
    """
    Plot histograms of the two prediction targets (reference mean glucose and CV). The dashed line marks
    the median.
    """
    fig, axes = plt.subplots(1, 2, figsize=(S.COL_WIDTH, 1.45))
    for ax, col, label, bins in [(axes[0], "ref_mean", "Mean glucose [mmol/L]", np.arange(3.75, 9.1, 0.2)),
                                 (axes[1], "ref_cv", "Glucose CV [%]", np.arange(6, 33, 1))]:
        ax.hist(t[col], bins=bins, color=S.PALETTE[0], edgecolor="white", linewidth=0.4)
        ax.axvline(t[col].median(), color="black", lw=0.8, ls="--")
        ax.set_xlabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Participants")
    fig.tight_layout(w_pad=1.0)
    return fig


def plot_daily_drift(day_tab: pd.DataFrame):
    """
    Show how glucose level and variability change over the study days, using the table from
    by_study_day. The top panel shows the 24 h and nocturnal means, the bottom panel the daily CV, and
    the reference period is shaded.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(S.COL_WIDTH, 2.7), sharex=True)
    x = day_tab["day"]
    for ax in (ax1, ax2):
        ax.axvspan(C.REF_DAYS[0] - 0.5, C.REF_DAYS[-1] + 0.5, color=S.REF_SHADE, zorder=0, lw=0)
    # Direct labels (above the 24 h series, below the nocturnal one) instead of a legend.
    for col, label, color, marker, va in [("mean", "24 h mean", S.PALETTE[0], "o", "bottom"),
                                          ("night_mean", "Nocturnal mean (00–04 h)", S.PALETTE[1], "s", "top")]:
        y, ci = day_tab[f"{col}_avg"], day_tab[f"{col}_ci95"]
        ax1.errorbar(x, y, yerr=ci, color=color, marker=marker, capsize=1.5, elinewidth=0.8)
        at = day_tab["day"] == 3
        y_text = (y + ci + 0.02)[at].item() if va == "bottom" else (y - ci - 0.02)[at].item()
        ax1.text(3.5, y_text, label, ha="center", va=va, fontsize=6.5)
    bottom = (day_tab["night_mean_avg"] - day_tab["night_mean_ci95"]).min() - 0.12
    ax1.set_ylim(bottom, (day_tab["mean_avg"] + day_tab["mean_ci95"]).max() + 0.03)
    ax1.set_ylabel("Glucose [mmol/L]")
    ax1.text(10, bottom + 0.02, "reference", ha="center", va="bottom", fontsize=6.5, color="#555555")
    ax2.errorbar(x, day_tab["cv_avg"], yerr=day_tab["cv_ci95"], color=S.PALETTE[2], marker="D", capsize=1.5,
                 elinewidth=0.8)
    ax2.set_ylabel("Daily CV [%]")
    ax2.set_xlabel("Study day")
    ax2.set_xticks(range(1, C.N_DAYS + 1))
    fig.tight_layout(h_pad=0.4)
    return fig


def hourly_table(cgm: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the population mean glucose for each study day and hour of day, giving one row per day and
    one column per hour.
    """
    return cgm.assign(hour=cgm["time"].dt.hour).groupby(["day", "hour"])["glucose"].mean().unstack("hour")


def plot_hourly_heatmap(hourly: pd.DataFrame):
    """
    Draw a heatmap of hourly glucose minus the 12-day average at the same hour, to show which hours of
    which study days differ from usual. The colour scale is centred on zero and a line marks the start
    of the reference period.
    """
    dev = hourly - hourly.mean(axis=0)
    lim = np.ceil(np.abs(dev.to_numpy()).max() * 10) / 10
    fig, ax = plt.subplots(figsize=(S.COL_WIDTH, 1.9))
    im = ax.imshow(dev.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   extent=(-0.5, 23.5, C.N_DAYS + 0.5, 0.5), interpolation="nearest")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Study day")
    ax.set_xticks(range(0, 24, 3))
    ax.set_yticks(range(1, C.N_DAYS + 1))
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(False)
    ax.axhline(C.REF_DAYS[0] - 0.5, color="black", lw=0.8)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Deviation [mmol/L]", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def main():
    """
    Run the exploratory analysis: load the processed data, then save the sample flow, cohort
    description, target summary, per-day and hourly tables, and the figures.
    """
    S.apply_paper_style()
    cgm, participants, targets = load_cgm(), load_participants(), load_targets()
    daily = S.daily_summary(cgm)

    flow = sample_flow()
    S.save_table(flow, "sample_flow")
    print(flow.to_string(index=False))

    S.save_table(participant_characteristics(participants, targets), "participant_characteristics")
    S.save_table(targets[["ref_mean", "ref_cv"]].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
                 .T.rename_axis("target").reset_index(), "targets_summary")

    day_tab = by_study_day(daily)
    S.save_table(day_tab, "by_study_day")
    S.save_table(coverage_table(daily), "coverage_by_study_day")
    print(day_tab.round(3).to_string(index=False))
    print(f"overall coverage: mean {daily['coverage'].mean():.3f}, min {daily['coverage'].min():.3f}")

    hourly = hourly_table(cgm)
    S.save_table(hourly.reset_index(), "hourly_by_study_day")

    S.save_figure(plot_targets(targets), "stats_targets")
    S.save_figure(plot_daily_drift(day_tab), "stats_daily_drift")
    S.save_figure(plot_hourly_heatmap(hourly), "stats_hourly_heatmap")


if __name__ == "__main__":
    main()