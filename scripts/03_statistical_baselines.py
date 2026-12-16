"""Statistical baselines for "how many CGM days are enough?".

(a) Direct short-window estimates of the days 8-12 targets, per input window (k, gap),
    with participant-bootstrap 95% CIs.
(b) Reliability: variance components of daily mean glucose and daily CV, ICC,
    Spearman-Brown curves, days required D for r = 0.8 / 0.9; pooled-CV (and
    pooled-mean) reliability by resampling days; correlation decay with lag.
(c) Sampling design: consecutive vs spread days, weekday-only vs weekend-including,
    with/without the study-day-locked excursion days, all subsets of days 1-7,
    evaluated against the days 8-12 reference and against the full 12-day value.
(d) Drift: linear mixed models of day-level metrics on study day and day of week.
(e) Shape of the early-morning excursions (prevalence, timing, peak-aligned profile)
    on the excursion days vs ordinary days, to check the test-meal hypothesis.

Outputs: results/stats/*.csv and figures/stats_*.{pdf,png}.

Usage: uv run python scripts/03_statistical_baselines.py
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src.cgm_days import config as C
from src.cgm_days import stats as S
from src.cgm_days.data import load_cgm, load_participants
from src.cgm_days.features import load_features, load_targets

N_BOOT = 1000
N_RESAMPLE = 500           # day-resampling repetitions in (b)
N_DRAWS = 200              # random subset draws for Pearson r in (c)
RELIABILITY_R = (0.8, 0.9)
# Study days with study-day-locked early-morning glucose excursions (independent of
# weekday; see figures/stats_hourly_heatmap), presumably protocol test meals.
EXCURSION_DAYS = (1, 2, 5, 6)
TARGETS = {"mean": ("ref_mean", "Mean glucose", "mmol/L"), "cv": ("ref_cv", "Glucose CV", "%")}


# ---------------------------------------------------------------------------
# (a) Direct estimates
# ---------------------------------------------------------------------------

def direct_estimates(targets: pd.DataFrame, boot_idx: np.ndarray) -> pd.DataFrame:
    """
    Evaluate the non-ML baselines. For every window (k, gap), the value measured on the input days is
    used as-is to predict the days 8-12 value. Predicting the cohort mean for everyone (computed
    in-sample) is added as a point of comparison. Errors come with bootstrap CIs.
    """
    rows = []
    for metric, (ref_col, _, _) in TARGETS.items():
        ref = targets[ref_col].to_numpy()
        # Context: predicting every participant with the cohort mean of the target (in-sample).
        rows.append({"target": metric, "method": "cohort_mean", "k": 0, "gap": np.nan, "last_day": np.nan,
                     **S.error_metrics(np.full_like(ref, ref.mean()), ref, boot_idx)})
        for k, gap in C.all_windows():
            f = load_features(k, gap).set_index("user_id").loc[targets["user_id"]]
            rows.append({"target": metric, "method": "direct", "k": k, "gap": gap,
                         "last_day": C.input_days(k, gap)[-1],
                         **S.error_metrics(f[metric].to_numpy(), ref, boot_idx)})
    return pd.DataFrame(rows)


def plot_direct(tab: pd.DataFrame):
    """
    Plot the MAE (top) and bias (bottom) of the direct estimates against the gap, with one line per
    input length k and one column per target.
    """
    colors = S.k_colors()
    fig, axes = plt.subplots(2, 2, figsize=(S.COL_WIDTH, 2.9), sharex=True)
    for j, (metric, (_, name, unit)) in enumerate(TARGETS.items()):
        t = tab[(tab["target"] == metric) & (tab["method"] == "direct")]
        null = tab[(tab["target"] == metric) & (tab["method"] == "cohort_mean")]["mae"].item()
        for row, stat in enumerate(("mae", "bias")):
            ax = axes[row, j]
            for k in C.INPUT_LENGTHS:
                tk = t[t["k"] == k]
                ax.fill_between(tk["gap"], tk[f"{stat}_lo"], tk[f"{stat}_hi"], color=colors[k], alpha=0.18, lw=0)
                ax.plot(tk["gap"], tk[stat], marker="o", color=colors[k], label=f"k = {k}")
            if stat == "mae":
                ax.axhline(null, color="black", ls=":", lw=0.8)
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, null - 0.12 * (hi - lo)), max(hi, null + 0.03 * (hi - lo)))
                ax.text(6.2, null, "cohort mean", ha="right", va="top", fontsize=6)
                ax.set_ylabel(f"MAE [{unit}]")
                ax.set_title(name, fontsize=7.5)
            else:
                ax.axhline(0, color="black", lw=0.6)
                ax.set_ylabel(f"Bias [{unit}]")
                ax.set_xlabel("Gap before day 8 [days]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), bbox_to_anchor=(0.5, -0.06),
               handlelength=1.4, columnspacing=0.9)
    axes[0, 0].set_xticks(range(0, 7))
    fig.tight_layout(h_pad=0.4, w_pad=0.8)
    return fig


# ---------------------------------------------------------------------------
# (b) Reliability
# ---------------------------------------------------------------------------

def variance_component_table(daily: pd.DataFrame, start_year: np.ndarray, boot_idx: np.ndarray) -> pd.DataFrame:
    """
    Split the variability of daily mean and daily CV into between- and within-participant parts, and
    derive the ICC and the number of days D needed for r = 0.8 and 0.9, with bootstrap CIs. Three
    variants are computed: raw, with the study-day effect removed, and with both the study-day effect
    and start-year level shifts removed.
    """
    rows = []
    for metric in ("mean", "cv"):
        Y = S.day_matrix(daily, metric)
        year_mean = pd.DataFrame(Y).groupby(start_year).transform("mean").to_numpy().mean(1, keepdims=True)
        variants = [("none", Y, False), ("study day", Y, True),
                    ("study day + start year", Y - year_mean + Y.mean(), True)]
        for adjustment, Yv, day_adj in variants:
            point = S.variance_components(Yv, day_adj)
            boot = S.variance_components(Yv[boot_idx], day_adj)
            row = {"metric": f"daily_{metric}", "adjustment": adjustment}
            for name in ("sigma2_b", "sigma2_w", "icc"):
                row[name] = point[name]
                row[f"{name}_lo"], row[f"{name}_hi"] = np.quantile(boot[name], [0.025, 0.975])
            for r in RELIABILITY_R:
                d_boot = S.days_required(r, boot["sigma2_w"], boot["sigma2_b"])
                row[f"D_r{r}"] = S.days_required(r, point["sigma2_w"], point["sigma2_b"])
                row[f"D_r{r}_lo"], row[f"D_r{r}_hi"] = np.quantile(d_boot, [0.025, 0.975])
            rows.append(row)
    return pd.DataFrame(rows)


def resampling_reliability(N, S_, SS, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate reliability empirically by correlating k-day estimates (random days from 1-12) with
    estimates from 5 other random days. Return the summary per (metric, k), and the effective single-day
    ICC and D fitted to these correlations under the parallel-days model.
    """
    ks = list(range(1, 8))
    raw = S.random_day_split_correlations(N, S_, SS, ks, k_ref=len(C.REF_DAYS), n_rep=N_RESAMPLE, rng=rng)
    summ = raw.groupby(["metric", "k"]).agg(
        r_disjoint=("r_disjoint", "mean"), r_disjoint_lo=("r_disjoint", lambda x: x.quantile(0.025)),
        r_disjoint_hi=("r_disjoint", lambda x: x.quantile(0.975)), r_full=("r_full", "mean"),
        r_full_lo=("r_full", lambda x: x.quantile(0.025)), r_full_hi=("r_full", lambda x: x.quantile(0.975)),
    ).reset_index()
    eff = []
    for metric, g in summ.groupby("metric"):
        icc = S.icc_from_split_correlations(g["k"], g["r_disjoint"], len(C.REF_DAYS))
        eff.append({"metric": f"pooled_{metric}", "icc_effective": icc,
                    **{f"D_r{r}": S.days_required(r, 1 - icc, icc) for r in RELIABILITY_R}})
    return summ, pd.DataFrame(eff)


def reliability_curve(vc: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Spearman-Brown reliability R_k for k = 1 to 12 days from each ICC estimate, along with
    the implied correlation with the true value, sqrt(R_k).
    """
    ks = np.arange(1, C.N_DAYS + 1)
    rows = []
    suffix = {"none": "", "study day": "_dayadj", "study day + start year": "_dayyearadj"}
    sources = [(f"{r.metric}{suffix[r.adjustment]}", r.icc, r.icc_lo, r.icc_hi) for r in vc.itertuples()]
    sources += [(f"{r.metric}_resampled", r.icc_effective, np.nan, np.nan) for r in eff.itertuples()]
    for name, icc, lo, hi in sources:
        for k in ks:
            rows.append({"source": name, "k": k, "reliability": S.spearman_brown(icc, k),
                         "reliability_lo": S.spearman_brown(lo, k), "reliability_hi": S.spearman_brown(hi, k),
                         "r_true": np.sqrt(S.spearman_brown(icc, k))})
    return pd.DataFrame(rows)


def plot_reliability(curve: pd.DataFrame, resamp: pd.DataFrame, direct: pd.DataFrame, eff: pd.DataFrame):
    """
    Plot the correlation against the number of input days, comparing the theoretical curves, the
    random-day resampling and the direct estimates observed with no gap.
    """
    fig, axes = plt.subplots(1, 2, figsize=(S.COL_WIDTH, 1.75), sharey=True)
    ks = np.arange(1, 8)
    r5 = lambda icc, k: np.sqrt(S.spearman_brown(icc, k) * S.spearman_brown(icc, len(C.REF_DAYS)))
    for ax, metric in zip(axes, TARGETS):
        icc = eff.loc[eff["metric"] == f"pooled_{metric}", "icc_effective"].item()
        c = curve[curve["source"] == f"pooled_{metric}_resampled"]
        c = c[c["k"] <= 7]
        ax.plot(c["k"], c["r_true"], color=S.PALETTE[0], label="vs true value (theory)")
        ax.plot(ks, r5(icc, ks), color=S.PALETTE[0], ls="--", lw=1.0, label="vs 5 random days (theory)")
        rs = resamp[resamp["metric"] == metric]
        ax.errorbar(rs["k"], rs["r_disjoint"], yerr=[rs["r_disjoint"] - rs["r_disjoint_lo"],
                    rs["r_disjoint_hi"] - rs["r_disjoint"]], color=S.PALETTE[0], marker="o", ls="none",
                    capsize=1.2, elinewidth=0.7, label="vs 5 random days (resampled)")
        d = direct[(direct["target"] == metric) & (direct["method"] == "direct") & (direct["gap"] == 0)]
        ax.errorbar(d["k"], d["pearson_r"], yerr=[d["pearson_r"] - d["pearson_r_lo"], d["pearson_r_hi"] - d["pearson_r"]],
                    color=S.PALETTE[5], marker="s", ls="-", lw=1.0, capsize=1.2, elinewidth=0.7,
                    label="days 8–12, preceding k days")
        for r in RELIABILITY_R:
            ax.axhline(r, color="#888888", ls=":", lw=0.7)
        ax.set_xlabel("Input days k")
        ax.set_xticks(ks)
        ax.set_title(TARGETS[metric][1], fontsize=7.5)
    axes[0].set_ylabel("Pearson r")
    axes[0].set_ylim(0.4, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.13), handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.6)
    return fig


def lag_table(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the correlation between two days as a function of the lag separating them, for daily mean,
    CV and nocturnal mean.
    """
    out = [S.lag_correlations(S.day_matrix(daily, m)).assign(metric=f"daily_{m}") for m in ("mean", "cv", "night_mean")]
    return pd.concat(out)[["metric", "lag", "corr", "n_pairs"]]


def plot_lag(lags: pd.DataFrame, vc: pd.DataFrame):
    """
    Plot the between-day correlation against the lag. The dashed lines show the ICC, which is the value
    expected if it did not depend on the lag (parallel days).
    """
    fig, ax = plt.subplots(figsize=(S.COL_WIDTH * 0.55, 1.6))
    for color, metric, label in [(S.PALETTE[0], "mean", "Daily mean"), (S.PALETTE[2], "cv", "Daily CV")]:
        t = lags[lags["metric"] == f"daily_{metric}"]
        ax.plot(t["lag"], t["corr"], marker="o", color=color)
        icc = vc.loc[(vc["metric"] == f"daily_{metric}") & (vc["adjustment"] == "none"), "icc"].item()
        ax.axhline(icc, color=color, ls="--", lw=0.8)
        ax.text(11, t["corr"].iloc[-1] - 0.04, label, ha="right", va="top", fontsize=6.5)
    ax.set_xlabel("Lag between days [days]")
    ax.set_ylabel("Between-day correlation")
    ax.set_xticks(range(1, C.N_DAYS, 2))
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# (c) Sampling design
# ---------------------------------------------------------------------------

def sampling_comparison(daily: pd.DataFrame, targets: pd.DataFrame, rng) -> pd.DataFrame:
    """
    Test whether the choice of input days matters, not only their number. All k-day subsets of days 1-7
    are evaluated and grouped by category (consecutive or not, weekend, excursion days). Two references
    are used: days 8-12 and all 12 days (which overlaps the input days). Each 7-day stretch has one
    Saturday and one Sunday, so weekend exposure is balanced across participants.
    """
    days = np.arange(1, C.N_DAYS + 1)
    N, S_, SS = (S.day_matrix(daily, c) for c in ("n", "s", "ss"))
    weekend = S.day_matrix(daily, "weekend").astype(bool)
    all_mean, _, all_cv = S.pooled_over_days(N, S_, SS, np.ones_like(N, dtype=bool))
    t = targets.set_index("user_id").sort_index()
    refs = {"days_8_12": {"mean": t["ref_mean"].to_numpy(), "cv": t["ref_cv"].to_numpy()},
            "all_12_days": {"mean": all_mean, "cv": all_cv}}

    subsets = S.day_subsets(range(1, C.REF_DAYS[0]), [k for k in C.INPUT_LENGTHS if k < 7])
    masks = np.stack([np.isin(days, sub) for sub in subsets["days"]])                     # subsets x days
    est_mean, _, est_cv = S.pooled_over_days(N[None], S_[None], SS[None], masks[:, None, :])  # subsets x users
    n_weekend = (weekend[None] & masks[:, None, :]).sum(-1)
    has_excursion = np.isin(days, EXCURSION_DAYS)[None] & masks
    n_users = N.shape[0]
    gap0 = subsets["days"].map(lambda d: d[-1] == C.REF_DAYS[0] - 1).to_numpy()

    def member(flag):  # broadcast a per-subset flag to subsets x users
        return np.repeat(np.asarray(flag)[:, None], n_users, 1)

    categories = [
        ("layout", "all subsets", member(np.ones(len(subsets), bool))),
        ("layout", "consecutive", member(subsets["consecutive"])),
        ("layout", "non-consecutive", member(~subsets["consecutive"])),
        ("layout", "consecutive, gap 0", member(subsets["consecutive"].to_numpy() & gap0)),
        ("weekend", "weekdays only", n_weekend == 0),
        ("weekend", "includes weekend", n_weekend > 0),
        ("excursion days", f"none of days {EXCURSION_DAYS}", member(~has_excursion.any(1))),
        ("excursion days", f"includes day in {EXCURSION_DAYS}", member(has_excursion.any(1))),
    ]
    rows = []
    for ref_name, ref in refs.items():
        for metric, est in (("mean", est_mean), ("cv", est_cv)):
            for k in subsets["k"].unique():
                in_k = (subsets["k"] == k).to_numpy()
                for factor, level, mem in categories:
                    m = mem[in_k]
                    if not m.any() or (k == 1 and factor == "layout" and level != "all subsets"
                                       and level != "consecutive, gap 0"):
                        continue
                    rows.append({"reference": ref_name, "target": metric, "k": k, "factor": factor, "level": level,
                                 "n_subsets": int(m.any(1).sum()),
                                 **S.subset_category_metrics(est[in_k], ref[metric], m, N_DRAWS, rng)})
    return pd.DataFrame(rows)


def plot_sampling(tab: pd.DataFrame):
    """
    Plot the MAE of the main categories of day subsets against k, using the days 8-12 reference, with
    one panel per target.
    """
    t = tab[tab["reference"] == "days_8_12"]
    series = [("layout", "consecutive", "Consecutive", S.PALETTE[0], "o", "-"),
              ("layout", "non-consecutive", "Non-consecutive", S.PALETTE[1], "s", "-"),
              ("weekend", "weekdays only", "Weekdays only", S.PALETTE[2], "^", "--"),
              ("weekend", "includes weekend", "Incl. weekend", S.PALETTE[3], "v", "--"),
              ("excursion days", f"none of days {EXCURSION_DAYS}", "No excursion day", S.PALETTE[5], "D", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(S.COL_WIDTH, 1.75))
    for ax, (metric, (_, name, unit)) in zip(axes, TARGETS.items()):
        tm = t[t["target"] == metric]
        for i, (factor, level, label, color, marker, ls) in enumerate(series):
            s = tm[(tm["factor"] == factor) & (tm["level"] == level)]
            ax.errorbar(s["k"] + 0.07 * (i - 2), s["mae"], yerr=[s["mae"] - s["mae_lo"], s["mae_hi"] - s["mae"]], color=color,
                        marker=marker, ls=ls, lw=1.0, capsize=1.2, elinewidth=0.7, label=label)
        ax.set_xlabel("Input days k (from days 1–7)")
        ax.set_ylabel(f"MAE [{unit}]")
        ax.set_xticks(sorted(tm["k"].unique()))
        ax.set_title(name, fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.14), handlelength=1.8,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    return fig


# ---------------------------------------------------------------------------
# (d) Drift mixed models
# ---------------------------------------------------------------------------

DRIFT_OUTCOMES = {"mean": "Daily mean [mmol/L]", "night_mean": "Nocturnal mean [mmol/L]", "cv": "Daily CV [%]"}


def _fit(formula, data, re_formula=None, reml=True):
    """
    Fit a linear mixed model grouped by participant, silencing convergence and runtime warnings.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return smf.mixedlm(formula, data, groups=data["user_id"], re_formula=re_formula).fit(reml=reml)


def _coef_table(res, outcome, model) -> pd.DataFrame:
    """
    Extract the fixed effects of a fitted model (estimate, 95% CI and p-value) as a table.
    """
    ci = res.conf_int()
    fe = res.fe_params.index
    return pd.DataFrame({"outcome": outcome, "model": model, "term": fe, "coef": res.fe_params.values,
                         "ci_lo": ci.loc[fe, 0].values, "ci_hi": ci.loc[fe, 1].values,
                         "p": res.pvalues.loc[fe].values})


def drift_models(daily: pd.DataFrame, participants: pd.DataFrame):
    """
    Test whether daily metrics drift over the study days or vary with the weekday. Model A uses study
    day and weekday as categories, with likelihood-ratio tests for each block. Model B uses a linear day
    trend, weekend and excursion indicators, and a participant-specific slope, and is also fitted per
    start year. Return the coefficients, tests, variances and yearly slopes.
    """
    d = daily.copy()
    d["day_c"] = d["day"] - (C.N_DAYS + 1) / 2
    d["excursion"] = d["day"].isin(EXCURSION_DAYS).astype(int)
    d = d.merge(participants[["user_id", "window_start"]], on="user_id")
    d["start_year"] = d["window_start"].dt.year
    # Categorical factors as strings (patsy's C() is shadowed by the config alias C).
    d["day_f"] = d["day"].map("d{:02d}".format)
    d["dow_f"] = d["dow"].map(lambda x: f"w{x}")
    coefs, lrts, vcs, years = [], [], [], []
    for y in DRIFT_OUTCOMES:
        dy = d.dropna(subset=[y])
        res_a = _fit(f"{y} ~ day_f + dow_f", dy)
        coefs.append(_coef_table(res_a, y, "A"))
        full = _fit(f"{y} ~ day_f + dow_f", dy, reml=False)
        for block, reduced in (("study day", f"{y} ~ dow_f"), ("day of week", f"{y} ~ day_f")):
            red = _fit(reduced, dy, reml=False)
            stat = 2 * (full.llf - red.llf)
            df = len(full.fe_params) - len(red.fe_params)
            lrts.append({"outcome": y, "dropped": block, "lr_stat": stat, "df": df, "p": sps.chi2.sf(stat, df)})
        vcs.append({"outcome": y, "model": "A", "sigma2_intercept": float(res_a.cov_re.iloc[0, 0]),
                    "sigma2_resid": res_a.scale, "sd_slope_per_day": np.nan})
        res_b = _fit(f"{y} ~ day_c + weekend + excursion", dy, re_formula="~day_c")
        coefs.append(_coef_table(res_b, y, "B"))
        vcs.append({"outcome": y, "model": "B", "sigma2_intercept": float(res_b.cov_re.iloc[0, 0]),
                    "sigma2_resid": res_b.scale, "sd_slope_per_day": float(np.sqrt(res_b.cov_re.iloc[1, 1]))})
        for year, dg in dy.groupby("start_year"):
            if dg["user_id"].nunique() < 20:
                continue
            rb = _fit(f"{y} ~ day_c + weekend + excursion", dg)
            ci = rb.conf_int().loc["day_c"]
            years.append({"outcome": y, "start_year": year, "n_participants": dg["user_id"].nunique(),
                          "level_mean": dg[y].mean(), "slope_per_day": rb.fe_params["day_c"],
                          "ci_lo": ci[0], "ci_hi": ci[1], "p": rb.pvalues["day_c"]})
    return pd.concat(coefs), pd.DataFrame(lrts), pd.DataFrame(vcs), pd.DataFrame(years)


def _effects(coefs: pd.DataFrame, outcome: str, prefix: str, ref_level: int) -> pd.DataFrame:
    """
    Select the model A effects of one factor (study day or weekday) and add the reference level with an
    effect of 0.
    """
    t = coefs[(coefs["model"] == "A") & (coefs["outcome"] == outcome) & coefs["term"].str.startswith(prefix)]
    t = t.assign(level=t["term"].str.extract(r"T\.[dw](\d+)", expand=False).astype(int))
    ref = pd.DataFrame({"level": [ref_level], "coef": [0.0], "ci_lo": [0.0], "ci_hi": [0.0]})
    return pd.concat([ref, t[["level", "coef", "ci_lo", "ci_hi"]]]).sort_values("level")


def plot_drift(coefs: pd.DataFrame):
    """
    Plot the model A effects with their CIs: study day compared with day 1 (left) and weekday compared
    with Monday (right).
    """
    fig, axes = plt.subplots(2, 2, figsize=(S.COL_WIDTH, 2.6), sharey="row",
                             gridspec_kw={"width_ratios": [C.N_DAYS, 7]})
    rows = [(("mean", "24 h mean", S.PALETTE[0], "o"), ("night_mean", "Nocturnal (00–04 h)", S.PALETTE[1], "s")),
            (("cv", "Daily CV", S.PALETTE[2], "D"),)]
    ylabels = ["Effect [mmol/L]", "Effect [% CV]"]
    for r, (series, ylabel) in enumerate(zip(rows, ylabels)):
        ax_day, ax_dow = axes[r]
        ax_day.axvspan(C.REF_DAYS[0] - 0.5, C.REF_DAYS[-1] + 0.5, color=S.REF_SHADE, zorder=0, lw=0)
        for i, (y, label, color, marker) in enumerate(series):
            shift = 0.12 * (i - (len(series) - 1) / 2)
            for ax, prefix, ref in ((ax_day, "day_f", 1), (ax_dow, "dow_f", 0)):
                t = _effects(coefs, y, prefix, ref)
                ax.errorbar(t["level"] + shift, t["coef"], yerr=[t["coef"] - t["ci_lo"], t["ci_hi"] - t["coef"]],
                            color=color, marker=marker, markersize=2.8, lw=1.0, capsize=1.0, elinewidth=0.7,
                            label=label)
        for ax in (ax_day, ax_dow):
            ax.axhline(0, color="black", lw=0.6)
        ax_day.set_ylabel(ylabel)
        ax_day.set_xticks([1, 2, 4, 6, 8, 10, 12])
        ax_dow.set_xticks(range(7), list("MTWTFSS"))
    axes[0, 1].legend(loc="upper left", handlelength=1.4, borderaxespad=0.1)
    axes[1, 1].legend(loc="upper left", handlelength=1.4, borderaxespad=0.1)
    axes[1, 0].set_xlabel("Study day (vs day 1)")
    axes[1, 1].set_xlabel("Weekday (vs Monday)")
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    return fig


# ---------------------------------------------------------------------------
# (e) Morning excursions
# ---------------------------------------------------------------------------

FASTING_WINDOW = (3 * 60, 5 * 60)     # minutes after midnight: baseline = median 03:00-05:00
MORNING_WINDOW = (4 * 60, 11 * 60)    # search window for the morning peak
SPIKE_RISE = 2.0                      # mmol/L above baseline for timing / shape statistics
DAY_GROUPS = {"days 1-2": (1, 2), "days 5-6": (5, 6), "days 3, 4, 7": (3, 4, 7), "days 8-12": tuple(C.REF_DAYS)}


def morning_peaks(cgm: pd.DataFrame) -> pd.DataFrame:
    """
    For each participant and day, find the fasting baseline (median glucose 03:00-05:00), the highest
    reading between 04:00 and 11:00, its time, and its rise above the baseline.
    """
    c = cgm.assign(minute=cgm["time"].dt.hour * 60 + cgm["time"].dt.minute, dow=cgm["time"].dt.day_of_week)
    base = c[c["minute"].between(*FASTING_WINDOW, inclusive="left")].groupby(["user_id", "day"])["glucose"].median()
    m = c[c["minute"].between(*MORNING_WINDOW, inclusive="left")]
    pk = m.loc[m.groupby(["user_id", "day"])["glucose"].idxmax(), ["user_id", "day", "minute", "glucose", "dow"]]
    pk = pk.rename(columns={"minute": "peak_minute", "glucose": "peak"}).merge(base.rename("base"), on=["user_id", "day"])
    pk["rise"] = pk["peak"] - pk["base"]
    group_of = {d: g for g, days in DAY_GROUPS.items() for d in days}
    pk["group"] = pk["day"].map(group_of)
    return pk


def aligned_profiles(cgm: pd.DataFrame, peaks: pd.DataFrame, window=(-120, 240)) -> pd.DataFrame:
    """
    Re-centre the glucose curves on the time of their morning peak so that their shapes can be averaged.
    Only spike days (rise >= SPIKE_RISE) are kept, and glucose is expressed relative to the fasting
    baseline.
    """
    sp = peaks[peaks["rise"] >= SPIKE_RISE]
    c = cgm.merge(sp[["user_id", "day", "peak_minute", "base", "group"]], on=["user_id", "day"])
    c["offset"] = c["time"].dt.hour * 60 + c["time"].dt.minute - c["peak_minute"]
    c = c[c["offset"].between(*window)].assign(rel=lambda x: x["glucose"] - x["base"])
    return c[["user_id", "day", "group", "offset", "rel"]]


def morning_excursion_table(peaks: pd.DataFrame, aligned: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise the prevalence, timing and shape of morning peaks for each group of study days, including
    a paired comparison of each participant with their own days 8-12.
    """
    def iqr(x):
        return x.quantile(0.75) - x.quantile(0.25)

    sp = peaks[peaks["rise"] >= SPIKE_RISE]
    ev = aligned.pivot_table(index=["user_id", "day", "group"], columns="offset", values="rel")
    dip = (ev.loc[:, 15:180].min(axis=1) < -0.3).groupby("group").mean()
    # Participant-level paired contrast with the same participant's days 8-12.
    rise_u = peaks.groupby(["user_id", "group"])["rise"].mean().unstack()
    rows = []
    for g in DAY_GROUPS:
        pg, sg = peaks[peaks["group"] == g], sp[sp["group"] == g]
        diff = rise_u[g] - rise_u["days 8-12"]
        rows.append({
            "group": g, "n_participant_days": len(pg),
            **{f"frac_rise_ge_{t}": (pg["rise"] >= t).mean() for t in (1.5, 2.0, 3.0)},
            "median_rise": pg["rise"].median(),
            "paired_rise_diff_vs_8_12_median": diff.median() if g != "days 8-12" else np.nan,
            "paired_frac_higher_than_8_12": (diff > 0).mean() if g != "days 8-12" else np.nan,
            "n_spike_days": len(sg),
            "peak_time_median_h": sg["peak_minute"].median() / 60,
            "peak_time_iqr_min": iqr(sg["peak_minute"]),
            "peak_time_median_h_weekday": sg.loc[sg["dow"] < 5, "peak_minute"].median() / 60,
            "peak_time_median_h_weekend": sg.loc[sg["dow"] >= 5, "peak_minute"].median() / 60,
            **{f"profile_at_{o:+d}min": ev.xs(g, level="group")[o].mean() for o in (-120, -60, 0, 60, 90, 120, 180)},
            "frac_dip_below_baseline_3h": dip[g],
        })
    return pd.DataFrame(rows)


def plot_morning_profile(aligned: pd.DataFrame):
    """
    Plot the average peak-aligned morning excursion for each group of study days (spike days only).
    """
    prof = aligned.groupby(["group", "offset"])["rel"].agg(["mean", "sem"]).reset_index()
    fig, ax = plt.subplots(figsize=(S.COL_WIDTH * 0.62, 1.7))
    styles = {"days 5-6": (S.PALETTE[5], "-"), "days 1-2": (S.PALETTE[1], "-"),
              "days 3, 4, 7": (S.PALETTE[4], "--"), "days 8-12": (S.PALETTE[0], "-")}
    for g, (color, ls) in styles.items():
        p = prof[prof["group"] == g]
        ax.fill_between(p["offset"], p["mean"] - 1.96 * p["sem"], p["mean"] + 1.96 * p["sem"], color=color, alpha=0.2, lw=0)
        ax.plot(p["offset"], p["mean"], color=color, ls=ls, lw=1.1, label=f"Days {g[5:].replace('-', '–')}")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Time from morning peak [min]")
    ax.set_ylabel("Glucose − fasting [mmol/L]")
    ax.set_xticks(range(-120, 241, 120))
    ax.set_xticks(range(-60, 241, 120), minor=True)
    ax.legend(loc="upper right", handlelength=1.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------

def main():
    """
    Run analyses (a) to (e) in order, then print and save their tables and figures.
    """
    S.apply_paper_style()
    rng = np.random.default_rng(C.RANDOM_SEED)
    cgm, participants = load_cgm(), load_participants()
    targets = load_targets().sort_values("user_id").reset_index(drop=True)
    daily = S.daily_summary(cgm)
    boot_idx = S.bootstrap_indices(len(targets), N_BOOT, C.RANDOM_SEED)

    # (a)
    direct = direct_estimates(targets, boot_idx)
    S.save_table(direct, "direct_estimates")
    print(direct[direct["gap"].fillna(0) == 0][["target", "method", "k", "mae", "mae_lo", "mae_hi", "bias",
                                                  "sd_err", "pearson_r"]].round(3).to_string(index=False))
    S.save_figure(plot_direct(direct), "stats_direct_estimates")

    # (b)
    start_year = participants.set_index("user_id").loc[targets["user_id"], "window_start"].dt.year.to_numpy()
    vc = variance_component_table(daily, start_year, boot_idx)
    S.save_table(vc, "variance_components")
    print(vc.round(3).to_string(index=False))
    N, S_, SS = (S.day_matrix(daily, c) for c in ("n", "s", "ss"))
    resamp, eff = resampling_reliability(N, S_, SS, rng)
    S.save_table(resamp, "reliability_resampling")
    S.save_table(eff, "reliability_effective_icc")
    print(resamp.round(3).to_string(index=False))
    print(eff.round(3).to_string(index=False))
    curve = reliability_curve(vc, eff)
    S.save_table(curve, "reliability_curve")
    S.save_figure(plot_reliability(curve, resamp, direct, eff), "stats_reliability")
    lags = lag_table(daily)
    S.save_table(lags, "lag_correlation")
    print(lags.round(3).to_string(index=False))
    S.save_figure(plot_lag(lags, vc), "stats_lag_correlation")

    # (c)
    samp = sampling_comparison(daily, targets, rng)
    S.save_table(samp, "sampling_comparison")
    print(samp[samp["reference"] == "days_8_12"].round(3).to_string(index=False))
    S.save_figure(plot_sampling(samp), "stats_sampling")

    # (d)
    coefs, lrts, vcs, years = drift_models(daily, participants)
    S.save_table(coefs, "drift_mixed_model_coefficients")
    S.save_table(lrts, "drift_mixed_model_lrt")
    S.save_table(vcs, "drift_mixed_model_variance")
    S.save_table(years, "drift_by_start_year")
    print(coefs[coefs["model"] == "B"].round(4).to_string(index=False))
    print(lrts.to_string(index=False))
    print(vcs.round(4).to_string(index=False))
    print(years.round(4).to_string(index=False))
    S.save_figure(plot_drift(coefs), "stats_drift_model")

    # (e)
    peaks = morning_peaks(cgm)
    aligned = aligned_profiles(cgm, peaks)
    morning = morning_excursion_table(peaks, aligned)
    S.save_table(morning, "morning_excursions")
    print(morning.round(3).T.to_string())
    S.save_figure(plot_morning_profile(aligned), "stats_morning_profile")


if __name__ == "__main__":
    main()