"""Checks of the variability metrics on synthetic signals with known values.

Run from the repository root: PYTHONPATH=. python -m pytest tests/
"""

import numpy as np
import pandas as pd
import pytest

from src.cgm_days import config as C
from src.cgm_days.features import conga, mage, modd, sd_roc


def series(values) -> pd.Series:
    """Glucose values on a regular 15-min grid starting at midnight."""
    index = pd.date_range("2024-01-01", periods=len(values), freq=C.BIN)
    return pd.Series(np.asarray(values, dtype=float), index=index)


def test_constant_signal_has_no_variability():
    x = series(np.full(2 * C.BINS_PER_DAY, 5.5))
    assert conga(x) == pytest.approx(0.0)
    assert sd_roc(x) == pytest.approx(0.0)
    assert modd(x) == pytest.approx(0.0)
    assert np.isnan(mage(x))  # SD is 0: MAGE is undefined


def test_linear_ramp():
    # +0.1 mmol/L per 15-min bin: every 1-h difference is 0.4 and every rate of change is equal
    x = series(5 + 0.1 * np.arange(40))
    assert conga(x) == pytest.approx(0.0, abs=1e-12)
    assert sd_roc(x) == pytest.approx(0.0, abs=1e-12)


def test_conga_known_value():
    # 1-h differences alternate between blocks of +1 and -1
    pattern = [5.0] * 4 + [6.0] * 4
    x = series(np.tile(pattern, 6))
    d = (np.tile(pattern, 6)[4:] - np.tile(pattern, 6)[:-4])
    assert conga(x) == pytest.approx(np.std(d, ddof=1))


def test_mage_square_wave():
    # 2-h plateaus alternating between 5 and 9: every excursion is 4 mmol/L (> 1 SD, about 2)
    x = series(np.tile([5.0] * 8 + [9.0] * 8, 6))
    assert mage(x) == pytest.approx(4.0)


def test_mage_ignores_small_oscillations():
    # one 4 mmol/L rise and fall with 0.2 mmol/L oscillations on top: only the large excursions count
    base = np.r_[np.full(24, 5.0), np.full(24, 9.0), np.full(24, 5.0)]
    noise = np.tile([0.0, 0.2], len(base) // 2)
    assert mage(series(base + noise)) == pytest.approx(4.0, abs=0.25)


def test_modd_day_to_day_shift():
    # the same daily profile, 1 mmol/L higher on day 2: MODD = 1
    day = 5 + np.sin(np.linspace(0, 2 * np.pi, C.BINS_PER_DAY, endpoint=False))
    x = series(np.r_[day, day + 1.0])
    assert modd(x) == pytest.approx(1.0)


def test_missing_bins_are_ignored():
    values = np.tile([5.0] * 4 + [6.0] * 4, 6)
    values[10] = np.nan
    x = series(values)
    assert np.isfinite(conga(x))
    assert np.isfinite(sd_roc(x))
