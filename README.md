# How many CGM days are enough?
> **CS-433 | Machine Learning @ EPFL**  
> Hosted by the **Digital Epidemiology Lab, EPFL** (Food & You cohort)  
> **Authors:** Lila Reinhardt, Isaure Imberton, Laetitia Espinosa

## Introduction

The project predicts each participant's **mean glucose** and **glucose coefficient of variation (CV)** over a fixed reference period (study days 8–12) from a short continuous glucose monitoring (CGM) recording of k ∈ {1, 2, 3, 5, 7} preceding days. Input windows end immediately before day 8 or leave a gap of g days. It compares direct estimates, statistical reliability baselines and learned models (ridge, random forest, LightGBM, a small neural network (MLP)), and analyses where and why prediction errors occur.

Report: [`report/report.pdf`](report/report.pdf) (source in `report/report.tex`).

<p align="center">
  <img src="figures/eval_error_vs_days_readme.png" alt="Prediction error (MAE) vs. recording length k" width="750">
</p>

## Setup

Requires Python 3.10+ (tested with Python 3.11). Create a virtual environment and install the dependencies:

```sh
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code is not installed as a package: run every script from the repository root with `PYTHONPATH=.` (see below).

## Data

The data are participant-level health records from the Food & You cohort. **They are not included in this repository.** They are stored in the Hugging Face dataset [lilarein/MLproject2](https://huggingface.co/datasets/lilarein/MLproject2), and `scripts/01_prepare_data.py` downloads them automatically into `data/` (git-ignored) if they are missing. If the dataset is private or gated, set a Hugging Face token first (`export HF_TOKEN=...` or `huggingface-cli login`).

To use a copy you downloaded yourself, place the two files in `data/`; files that are already present are never downloaded again:

| File | Content |
|---|---|
| `glucose.csv` | `read_at`, `user_id`, `val`: FreeStyle Libre readings in mmol/L, ~15-min interval |
| `metadata.csv` | One row per participant: cohort, demographics, anthropometrics, questionnaire answers |

The raw files and all derived participant-level data (`data/processed/`, `results/predictions/`) are git-ignored; only aggregated results and figures are versioned.

## Reproducing the results

Run the scripts in order from the repository root:

```sh
PYTHONPATH=. python scripts/01_prepare_data.py          # ~30 s    cleaning, 12-day windows, targets, frozen splits, features
PYTHONPATH=. python scripts/02_eda.py                   # ~5 s     sample flow, targets, drift plots, hourly heatmap
PYTHONPATH=. python scripts/03_statistical_baselines.py # ~10 s    direct estimates, ICC / D formula, lag correlations, drift mixed model
PYTHONPATH=. python scripts/04_train_models.py          # ~35 min  nested-CV benchmark of every model on 22 windows x 25 splits, validation and learning curves
PYTHONPATH=. python scripts/05_evaluate.py              # ~5 s     MAE/bias vs days with CIs, gap curves, error analysis
PYTHONPATH=. python scripts/06_periods.py               # ~2.5 min optional: same analysis per period of the day
```

Timings were measured on a MacBook with an Apple M4 chip (10 cores); scripts 04 and 06 use all cores. Script 05 needs the predictions written by script 04, and every script needs the outputs of script 01.

Every random component uses seed 0, so reruns give identical numbers.

### Where each element of the report comes from

| Report | File | Produced by |
|---|---|---|
| Fig. 1 (drift heatmap) | `figures/stats_hourly_heatmap.png` | `02_eda.py` |
| Fig. 2 (reliability) | `figures/stats_reliability.png` | `03_statistical_baselines.py` |
| Fig. 3 (MAE vs days) | `figures/eval_error_vs_days.png` | `05_evaluate.py` |
| Fig. 4 (observed vs predicted CV) | `figures/eval_scatter_ref_cv.png` | `05_evaluate.py` |
| Table I (MAE at gap 0) | `results/evaluation/regression_metrics.csv` (with CIs: `results/evaluation/table_mae_by_k.tex`) | `05_evaluate.py` |
| Selected hyper-parameters | `results/models/hparams.csv` | `04_train_models.py` |
| Fold standard deviations | `results/models/summary_regression.csv` | `04_train_models.py` |
| Validation and learning curves | `figures/models_validation_curves.png`, `figures/models_learning_curves.png` | `04_train_models.py` |

## Study design

| Choice | Value |
|---|---|
| Cohort | Food & You cohort B; 864 participants with CGM → **667** with ≥ 12 consecutive complete days |
| Time zone | Raw timestamps are UTC (verified on daylight-saving nights); converted to Europe/Zurich, so days and hours are local |
| Cleaning | Values outside the sensor range 2.2–27.8 mmol/L and flat-line runs of ≥ 12 identical consecutive readings (3–5 h, sensor artefact) removed: 3,202 readings (0.3 %) |
| Binning | 15-min bins on the UTC grid; a reading ≥ 10 min after another in the same bin moves to the next bin, closer readings (overlapping sensors) are averaged |
| Complete day | ≥ 75 % of the 96 bins present |
| Study day 1 | First day of the first run of 12 consecutive complete days (the sensor-insertion day is partial and skipped) |
| Targets | Mean glucose and CV (SD / mean, %) pooled over days 8–12 |
| Input window (k, gap) | Days `[8 − gap − k, 7 − gap]`, with gap ≤ 7 − k (22 windows) |
| Evaluation | 5 × 5-fold cross-validation over **participants**, frozen in `data/processed/splits.parquet` and shared by every method |
| Tuning | Inner 5-fold CV on the outer-training participants; preprocessing fit inside training folds only |
| Uncertainty | 1000 participant-bootstrap resamples (seed 0), shared across methods so that differences are paired |

## Repository layout

```
data/                      raw CSV files (downloaded from Hugging Face if missing) and data/processed/ (git-ignored)
src/cgm_days/              shared library (imported with PYTHONPATH=.)
  config.py                paths, Hugging Face download of the raw data, study-design constants, input_days(k, gap)
  data.py                  loading, 15-min binning, 12-day window selection, covariates, frozen splits
  features.py              29 window features (incl. CONGA, MAGE, SD of rate of change, MODD) and targets
  stats.py                 variance components, ICC, Spearman-Brown, D formula, bootstrap, figure style
  models.py                model zoo (incl. a small MLP) and nested cross-validation
  periods.py               features and targets per period of the day (night, morning, afternoon, evening)
  model_diagnostics.py     validation and learning curves
  evaluation.py            metrics, paired bootstrap, error concentration
scripts/01..06_*.py        pipeline steps (see above)
tests/test_features.py     checks of CONGA, SD of rate of change, MAGE and MODD on synthetic signals
results/
  stats/                   statistical baselines and EDA tables
  predictions/             out-of-fold predictions of every model (participant-level: git-ignored, regenerate with 04)
  models/                  summaries, selected hyper-parameters, importances
  evaluation/              error analysis tables (+ LaTeX tables used in the report)
figures/                   all figures (PNG); prefixes stats_, models_, eval_, periods_
report/                    LaTeX source, bibliography and compiled PDF
```

## Notes on implementation

- **Glycaemic variability metrics.** CONGA, MAGE and the SD of the rate of change follow the definitions of the R package [iglu](https://irinagain.github.io/iglu/) (Broll et al., 2021). We re-implemented them in Python (`features.py`) because `iglu-py` only wraps the R package and needs a working R installation. The implementations are checked on synthetic signals with known values in `tests/test_features.py` (run `PYTHONPATH=. python -m pytest tests/`, requires `pytest`).
- **Fasting glucose.** Meal timestamps were not used, so fasting glucose is approximated by the 04:00–06:00 mean.
- **Model selection.** Ridge on CGM features is the primary model, declared in advance. An "inner-CV selected" method picks the best model per split using training data only. Test folds are never used for selection.

## External libraries

scikit-learn (Pedregosa et al., 2011), LightGBM (Ke et al., 2017), statsmodels (Seabold & Perktold, 2010), pandas, numpy, scipy, matplotlib, joblib, pyarrow, huggingface_hub (data download). Metric definitions follow iglu (Broll et al., 2021).
