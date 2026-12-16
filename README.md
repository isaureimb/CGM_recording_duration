# How many CGM days are enough?
> **CS-433 | Machine Learning @ EPFL**  
> Project in collaboration with the **Food & You** lab  
> **Authors:** Lila Reinhardt, Isaure Imberton, Laetitia Espinosa

## Introduction

The project predicts each participant's **mean glucose** and **glucose coefficient of variation (CV)** over a fixed reference period (study days 8–12) from a short continuous glucose monitoring (CGM) recording of k ∈ {1, 2, 3, 5, 7} preceding days. Input windows end immediately before day 8 or leave a gap of g days. It compares direct estimates, statistical reliability baselines and learned models (ridge, random forest, LightGBM), and analyses where and why prediction errors occur.

Report: [`report/report.pdf`](report/report.pdf) (source in `report/report.tex`).

<p align="center">
  <img src="figures/eval_error_vs_days_readme.png" alt="Prediction error (MAE) vs. recording length k" width="750">
</p>

## Setup

Requires Python 3.10+ (tested on Python 3.10–3.12). Create a virtual environment and install the dependencies and local package in editable mode:

```sh
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . 
```

## Data

The data are participant-level health records from the Food & You cohort. **They are not included in this repository** and must be downloaded from [this dataset](https://www.kaggle.com/datasets/pubreinhardt/how-many-cgm-days-are-enough). Place the two files in the `data/` folder at the repository root, or point `CGM_RAW_DIR` to their folder:

| File | Content |
|---|---|
| `glucose.csv` | `read_at`, `user_id`, `val`: FreeStyle Libre readings in mmol/L, ~15-min interval |
| `metadata.csv` | One row per participant: cohort, demographics, anthropometrics, questionnaire answers |

All derived participant-level data (`data/processed/`, `results/predictions/`) are git-ignored; only aggregated results and figures are versioned.

## Reproducing the results

Run the scripts in order from the repository root:

```sh
python scripts/01_prepare_data.py          # ~20 s   cleaning, 12-day windows, targets, frozen splits, features
python scripts/02_eda.py                   # ~10 s   sample flow, cohort table, drift plots
python scripts/03_statistical_baselines.py # ~20 s   direct estimates, ICC / D formula, sampling designs, drift mixed model
python scripts/04_train_models.py          # ~25 min nested-CV benchmark of every model on 22 windows x 25 splits
python scripts/05_evaluate.py              # ~20 s   error analysis, CIs, minimum-days table, classification`

Useful options:
- `04_train_models.py --quick` runs only gap 0 and one CV repeat (a few minutes).
- `04_train_models.py --skip-benchmark` recomputes summaries from saved predictions.
- `04_train_models.py --start-year-sensitivity` runs the start-year sensitivity analysis only.
- `05_evaluate.py --summary PATH` saves a markdown summary of every result with exact numbers.

Every random component uses seed 0, so reruns give identical numbers.
```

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
src/cgm_days/              shared library (installed in editable mode via pip install -e .)
  config.py                paths, study-design constants, input_days(k, gap)
  data.py                  loading, 15-min binning, 12-day window selection, covariates, frozen splits
  features.py              29 window features (incl. CONGA, MAGE, SD of rate of change, MODD) and targets
  stats.py                 variance components, ICC, Spearman-Brown, D formula, bootstrap, figure style
  models.py                model zoo and nested cross-validation (regression + high-CV classification)
  model_diagnostics.py     validation and learning curves
  evaluation.py            metrics, paired bootstrap, error concentration, minimum-days table
scripts/01..05_*.py        pipeline steps (see above)
results/
  stats/                   statistical baselines and EDA tables
  predictions/             out-of-fold predictions of every model (participant-level: git-ignored, regenerate with 04)
  models/                  per-fold metrics, summaries, selected hyper-parameters, importances
  evaluation/              error analysis tables (+ LaTeX tables used in the report)
figures/                   all figures (PDF + PNG); prefixes stats_, models_, eval_
report/                    LaTeX source, bibliography and compiled PDF
```

## Notes on implementation

- **Glycaemic variability metrics.** CONGA, MAGE and the SD of the rate of change follow the definitions of the R package [iglu](https://irinagain.github.io/iglu/) (Broll et al., 2021). We re-implemented them in Python (`features.py`) because `iglu-py` only wraps the R package and needs a working R installation. The implementations are checked on synthetic signals with known values.
- **Fasting glucose.** Meal timestamps were not used, so fasting glucose is approximated by the 04:00–06:00 mean.
- **Model selection.** Ridge (CGM features) and L2 logistic regression are the primary models, declared in advance. An "inner-CV selected" method picks the best model per split using training data only. Test folds are never used for selection.

## External libraries

scikit-learn (Pedregosa et al., 2011), LightGBM (Ke et al., 2017), statsmodels (Seabold & Perktold, 2010), pandas, numpy, scipy, matplotlib, seaborn. Metric definitions follow iglu (Broll et al., 2021).
