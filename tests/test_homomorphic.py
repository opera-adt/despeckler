from typing import Any

import numpy as np
import pytest

from despeckler import despeckle_homomorphic
from reference import homomorphic, speckle


SWEEPS: dict[str, Any] = {'max_num_iter': 15, 'eps': 0.0}


def difference_db(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(10 * np.log10(a / b))


def test_matches_the_reference() -> None:
    intensity = speckle((140, 100))
    expected = homomorphic(intensity, weight=0.2, **SWEEPS)
    result = despeckle_homomorphic(intensity, weight=0.2, **SWEEPS)
    assert result.dtype == np.float32
    assert difference_db(result, expected).max() < 1e-4


def test_matches_the_reference_around_nodata() -> None:
    intensity = speckle((140, 100), seed=1)
    intensity[100:] = np.nan
    expected = homomorphic(intensity, weight=0.2, **SWEEPS)
    result = despeckle_homomorphic(intensity, weight=0.2, **SWEEPS)
    valid = np.isfinite(intensity)
    assert np.array_equal(np.isnan(result), ~valid)
    assert difference_db(result, expected)[valid].max() < 1e-4


def test_reduces_speckle_on_flat_ground() -> None:
    intensity = (0.1 * np.random.default_rng(2).gamma(4.0, 1 / 4.0, (128, 128))).astype('float32')
    result = despeckle_homomorphic(intensity)
    assert result.std() < 0.3 * intensity.std()


def test_output_stays_inside_the_clip() -> None:
    intensity = speckle((64, 64), seed=3)
    intensity[10, 10] = 50.0
    intensity[20, 20] = 0.0
    intensity[30, 30] = -1.0
    result = despeckle_homomorphic(intensity, clip=(1e-3, 0.2))
    assert np.isfinite(result).all()
    assert result.min() >= 1e-3
    assert result.max() <= 0.2


def test_rejects_a_clip_that_reaches_zero() -> None:
    with pytest.raises(ValueError, match='above zero'):
        despeckle_homomorphic(speckle((16, 16)), clip=(0.0, 1.0))
