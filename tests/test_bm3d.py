import numpy as np
import pytest

from despeckler import despeckle_bm3d, despeckle_midal
from reference import mulog_bm3d, speckle


LOOKS = 7.0


def difference_db(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(10 * np.log10(a / b))


@pytest.mark.parametrize('looks', [1.0, 4.0, 7.0])
def test_one_iteration_is_the_bm3dornl_prior(looks: float) -> None:
    pytest.importorskip('bm3dornl')
    intensity = speckle((96, 120), looks=looks)
    expected = mulog_bm3d(intensity, looks, admm_iter=1)
    result = despeckle_bm3d(intensity, looks, admm_iter=1, block_size=None)
    assert result.dtype == np.float32
    assert difference_db(result, expected).max() < 1e-4


def test_two_iterations_stay_tight_to_mulog_with_the_bm3dornl_prior() -> None:
    pytest.importorskip('bm3dornl')
    intensity = speckle((128, 160), seed=1)
    expected = mulog_bm3d(intensity, LOOKS, admm_iter=2)
    result = despeckle_bm3d(intensity, LOOKS, admm_iter=2, block_size=None)
    assert np.percentile(difference_db(result, expected), 99) < 0.02


@pytest.mark.parametrize('settings', [{}, {'step_size': 3}, {'sigma_scale': 0.75}, {'max_matches': 8}])
def test_defaults_stay_near_mulog_with_the_bm3dornl_prior(settings: dict) -> None:
    pytest.importorskip('bm3dornl')
    intensity = speckle((128, 160), seed=1)
    expected = mulog_bm3d(intensity, LOOKS, **settings)
    result = despeckle_bm3d(intensity, LOOKS, block_size=None, **settings)
    assert np.median(difference_db(result, expected)) < 0.05


def test_removes_speckle_and_keeps_the_mean_of_flat_ground() -> None:
    intensity = (0.05 * np.random.default_rng(2).gamma(LOOKS, 1 / LOOKS, (160, 160))).astype('float32')
    result = despeckle_bm3d(intensity, LOOKS)
    assert abs(result.mean() / 0.05 - 1) < 0.03
    assert result.std() < 0.3 * intensity.std()


def test_is_closer_to_a_piecewise_constant_truth_than_tv() -> None:
    rows, cols = np.mgrid[:192, :192]
    truth = 0.05 + 0.2 * ((rows // 16 + cols // 16) % 2)
    intensity = speckle((192, 192), seed=3)
    error = {
        'bm3d': np.sqrt(np.mean(10 * np.log10(despeckle_bm3d(intensity, LOOKS) / truth) ** 2)),
        'tv': np.sqrt(np.mean(10 * np.log10(despeckle_midal(intensity, LOOKS) / truth) ** 2)),
    }
    assert error['bm3d'] < error['tv']


def test_nodata_is_restored() -> None:
    intensity = speckle((150, 130), seed=4)
    rows, cols = np.mgrid[:150, :130]
    intensity[np.hypot(rows - 40, cols - 90) < 30] = np.nan
    intensity[120:] = np.inf
    result = despeckle_bm3d(intensity, LOOKS, block_size=64, halo=16)
    assert np.array_equal(np.isnan(result), ~np.isfinite(intensity))
    assert (result[np.isfinite(intensity)] > 0).all()


def test_all_nodata_stays_nodata() -> None:
    assert np.isnan(despeckle_bm3d(np.full((40, 40), np.nan, 'float32'), LOOKS)).all()


def test_blocks_stay_close_to_the_whole_image() -> None:
    intensity = speckle((300, 300), seed=5)
    whole = despeckle_bm3d(intensity, LOOKS, block_size=None)
    blocked = despeckle_bm3d(intensity, LOOKS, block_size=128, halo=64)
    assert np.median(difference_db(blocked, whole)) < 0.05


@pytest.mark.parametrize(('block', 'halo'), [(128, 40), (100, 37), (64, 64)])
def test_one_pass_does_not_depend_on_the_block_layout(block: int, halo: int) -> None:
    intensity = speckle((300, 280), seed=7)
    whole = despeckle_bm3d(intensity, LOOKS, admm_iter=1, block_size=None)
    blocked = despeckle_bm3d(intensity, LOOKS, admm_iter=1, block_size=block, halo=halo)
    difference = difference_db(blocked, whole)
    assert np.median(difference) < 1e-3
    assert np.percentile(difference, 99) < 0.05


@pytest.mark.parametrize('shape', [(131, 150), (97, 203), (64, 67)])
def test_the_last_rows_and_columns_are_filtered(shape: tuple[int, int]) -> None:
    intensity = (0.05 * np.random.default_rng(8).gamma(LOOKS, 1 / LOOKS, shape)).astype('float32')
    change = difference_db(despeckle_bm3d(intensity, LOOKS, admm_iter=1), intensity)
    assert change[-1].mean() > 0.5 * change[shape[0] // 2].mean()
    assert change[:, -1].mean() > 0.5 * change[:, shape[1] // 2].mean()


@pytest.mark.parametrize('shape', [(3, 40), (40, 5), (1, 1)])
def test_images_smaller_than_a_patch_are_padded(shape: tuple[int, int]) -> None:
    result = despeckle_bm3d(speckle(shape, seed=9), LOOKS)
    assert result.shape == shape
    assert np.isfinite(result).all()


def test_one_pass_does_not_depend_on_the_thread_count() -> None:
    intensity = speckle((160, 160), seed=6)
    one = despeckle_bm3d(intensity, LOOKS, admm_iter=1, n_threads=1)
    assert difference_db(one, despeckle_bm3d(intensity, LOOKS, admm_iter=1, n_threads=4)).max() < 1e-3


def test_repeats_exactly_and_drifts_little_across_thread_counts() -> None:
    intensity = speckle((160, 160), seed=6)
    one = despeckle_bm3d(intensity, LOOKS, n_threads=1)
    assert np.array_equal(one, despeckle_bm3d(intensity, LOOKS, n_threads=1))
    assert np.median(difference_db(one, despeckle_bm3d(intensity, LOOKS, n_threads=4))) < 0.05


@pytest.mark.parametrize(
    'bad',
    [
        {'looks': 0.0},
        {'looks': 7.0, 'sigma_scale': 0.0},
        {'looks': 7.0, 'admm_iter': 0},
        {'looks': 7.0, 'step_size': 0},
        {'looks': 7.0, 'clip': (0.0, 1.0)},
    ],
)
def test_rejects_bad_parameters(bad: dict) -> None:
    with pytest.raises(ValueError, match='must'):
        despeckle_bm3d(speckle((16, 16)), **bad)
