from collections.abc import Callable

import numpy as np
import pytest

from despeckler import denoise_tv_bregman, despeckle_homomorphic, despeckle_midal


LOOKS = 7.7
ROUTINES = {
    'tv': lambda image, **blocks: denoise_tv_bregman(image, weight=5.0, **blocks),
    'homomorphic': lambda image, **blocks: despeckle_homomorphic(image, **blocks),
    'admm': lambda image, **blocks: despeckle_midal(image, LOOKS, solver='admm', **blocks),
    'direct': lambda image, **blocks: despeckle_midal(image, LOOKS, solver='direct', **blocks),
}


def power_bias_db(noisy: np.ndarray, despeckled: np.ndarray) -> float:
    valid = np.isfinite(noisy)
    return float(10 * np.log10(despeckled[valid].mean() / noisy[valid].mean()))


@pytest.mark.parametrize('routine', ROUTINES.values(), ids=ROUTINES.keys())
def test_nodata_and_sign_survive_on_a_real_burst_corner(rtc_crop: np.ndarray, routine: Callable) -> None:
    assert np.isnan(rtc_crop).mean() > 0.5
    result = routine(rtc_crop)
    assert np.array_equal(np.isnan(result), np.isnan(rtc_crop))
    assert (result[np.isfinite(rtc_crop)] > 0).all()


@pytest.mark.parametrize('routine', ROUTINES.values(), ids=ROUTINES.keys())
def test_blocks_stay_close_to_the_whole_image_on_real_data(rtc_crop: np.ndarray, routine: Callable) -> None:
    whole = routine(rtc_crop, block_size=None)
    blocked = routine(rtc_crop, block_size=64, halo=32)
    valid = np.isfinite(rtc_crop)
    assert np.median(np.abs(10 * np.log10(blocked[valid] / whole[valid]))) < 0.05


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_midal_loses_less_power_than_db_averaging(rtc_crop: np.ndarray, solver: str) -> None:
    homomorphic = power_bias_db(rtc_crop, despeckle_homomorphic(rtc_crop))
    midal = power_bias_db(rtc_crop, despeckle_midal(rtc_crop, LOOKS, solver=solver))
    assert homomorphic < -0.3
    assert abs(midal) < 0.5 * abs(homomorphic)
