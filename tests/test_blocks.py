from typing import Any

import numpy as np
import pytest
from skimage.restoration import denoise_tv_bregman as skimage_tv

from despeckler import denoise_tv_bregman, despeckle_homomorphic
from reference import fill_nearest, speckle, to_db, tv_blocks


SWEEPS: dict[str, Any] = {'max_num_iter': 15, 'eps': 0.0}


@pytest.mark.parametrize(('block', 'halo'), [(128, 32), (100, 0), (64, 200)])
def test_blocks_match_the_reference_blocks(block: int, halo: int) -> None:
    image = to_db(speckle((300, 260)))
    expected = tv_blocks(image, lambda window: skimage_tv(window, weight=0.2, **SWEEPS), block, halo)
    result = denoise_tv_bregman(image, weight=0.2, block_size=block, halo=halo, **SWEEPS)
    assert np.abs(result - expected).max() < 1e-4


def test_blocks_stay_close_to_the_whole_image() -> None:
    intensity = speckle((300, 300), seed=1)
    whole = despeckle_homomorphic(intensity, block_size=None)
    blocked = despeckle_homomorphic(intensity, block_size=128, halo=64)
    difference_db = np.abs(10 * np.log10(blocked / whole))
    assert np.median(difference_db) < 0.05
    assert difference_db.max() < 0.5


def test_thread_count_does_not_change_the_result() -> None:
    image = to_db(speckle((300, 260), seed=2))
    one = denoise_tv_bregman(image, weight=0.2, block_size=64, n_threads=1)
    many = denoise_tv_bregman(image, weight=0.2, block_size=64, n_threads=4)
    assert np.array_equal(one, many)


def test_one_block_is_the_whole_image() -> None:
    image = to_db(speckle((150, 90), seed=3))
    whole = denoise_tv_bregman(image, weight=0.2, block_size=None)
    assert np.array_equal(denoise_tv_bregman(image, weight=0.2, block_size=150, halo=40), whole)
    assert np.array_equal(denoise_tv_bregman(image, weight=0.2), whole)


def test_nodata_is_filled_from_the_nearest_valid_pixel() -> None:
    image = to_db(speckle((120, 90), seed=4))
    image[80:] = np.nan
    image[:, :7] = np.nan
    valid = np.isfinite(image)
    expected = skimage_tv(fill_nearest(image, valid), weight=0.2, **SWEEPS)
    result = denoise_tv_bregman(image, weight=0.2, block_size=None, **SWEEPS)
    assert np.array_equal(np.isnan(result), ~valid)
    assert np.abs(result - expected)[valid].max() < 1e-4


def test_nodata_mask_survives_blocks() -> None:
    image = to_db(speckle((200, 200), seed=5))
    rows, cols = np.mgrid[:200, :200]
    image[np.hypot(rows - 60, cols - 140) < 45] = np.nan
    image[150:, :30] = np.inf
    result = denoise_tv_bregman(image, weight=0.2, block_size=64, halo=16)
    assert np.array_equal(np.isnan(result), ~np.isfinite(image))
    assert np.isfinite(result[np.isfinite(image)]).all()


def test_a_block_without_data_is_left_empty() -> None:
    image = to_db(speckle((128, 128), seed=6))
    image[:64, :64] = np.nan
    result = denoise_tv_bregman(image, weight=0.2, block_size=64, halo=8)
    assert np.isnan(result[:64, :64]).all()
    assert np.isfinite(result[64:, :]).all()
    assert np.isfinite(result[:, 64:]).all()


def test_all_nodata_stays_nodata() -> None:
    assert np.isnan(denoise_tv_bregman(np.full((70, 50), np.nan, 'float32'), block_size=32)).all()
