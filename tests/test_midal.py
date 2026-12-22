from typing import Any

import numpy as np
import pytest

from despeckler import despeckle_midal
from reference import direct, fill_nearest, mulog, speckle


LOOKS = 7.0
SWEEPS: dict[str, Any] = {'max_num_iter': 10, 'eps': 0.0}
MULOG: dict[str, Any] = {'solver': 'admm', 'warm_start': False, 'admm_iter': 6, 'newton_iter': 3}
CONVERGED: dict[str, Any] = {'eps': 1e-6, 'max_num_iter': 3000}
BORDER = 16


def difference_db(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(10 * np.log10(a / b))


def interior(x: np.ndarray) -> np.ndarray:
    return x[BORDER:-BORDER, BORDER:-BORDER]


@pytest.mark.parametrize('looks', [1.0, 4.0, 7.0])
@pytest.mark.parametrize('isotropic', [True, False])
def test_cold_start_matches_the_reference_at_equal_sweeps(looks: float, isotropic: bool) -> None:
    intensity = speckle((96, 120), looks=looks)
    settings: dict[str, Any] = {'admm_iter': 4, 'newton_iter': 3, 'isotropic': isotropic, **SWEEPS}
    expected = mulog(intensity, looks, weight=0.2, **settings)
    result = despeckle_midal(intensity, looks, weight=0.2, solver='admm', warm_start=False, **settings)
    assert result.dtype == np.float32
    assert difference_db(result, expected).max() < 1e-3


def test_mulog_settings_stay_close_to_the_reference() -> None:
    intensity = speckle((128, 128), seed=1)
    expected = mulog(intensity, LOOKS, weight=0.2)
    result = despeckle_midal(intensity, LOOKS, **MULOG)
    assert np.sqrt(np.mean(difference_db(result, expected) ** 2)) < 0.02


@pytest.mark.parametrize('looks', [1.0, 7.0])
def test_warm_and_cold_start_converge_to_the_same_image(looks: float) -> None:
    intensity = speckle((80, 80), seed=2, looks=looks)
    admm: dict[str, Any] = {'solver': 'admm', **CONVERGED}
    cold = despeckle_midal(intensity, looks, warm_start=False, admm_iter=150, newton_iter=3, **admm)
    warm = despeckle_midal(intensity, looks, warm_start=True, admm_iter=400, newton_iter=1, **admm)
    assert difference_db(warm, cold).max() < 0.02


@pytest.mark.parametrize('looks', [1.0, 7.0])
@pytest.mark.parametrize('sweeps', [1, 6])
def test_direct_matches_the_reference_sweep_for_sweep(looks: float, sweeps: int) -> None:
    intensity = speckle((24, 30), seed=9, looks=looks, tile=8)
    expected = direct(intensity, looks, weight=0.2, max_num_iter=sweeps, eps=0.0)
    result = despeckle_midal(intensity, looks, weight=0.2, solver='direct', max_num_iter=sweeps, eps=0.0)
    assert difference_db(result, expected).max() < 1e-3


@pytest.mark.parametrize('looks', [1.0, 7.0])
def test_direct_converges_to_the_admm_image_away_from_the_border(looks: float) -> None:
    intensity = speckle((96, 96), seed=3, looks=looks)
    admm = despeckle_midal(intensity, looks, solver='admm', admm_iter=400, **CONVERGED)
    direct = despeckle_midal(intensity, looks, solver='direct', **CONVERGED)
    assert difference_db(interior(direct), interior(admm)).max() < 0.02


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_defaults_are_closer_to_converged_than_the_mulog_settings(solver: str) -> None:
    intensity = speckle((160, 160), seed=4, looks=2.0)
    converged = interior(despeckle_midal(intensity, 2.0, solver='admm', admm_iter=400, **CONVERGED))
    mulog_settings = interior(despeckle_midal(intensity, 2.0, **MULOG))
    default = interior(despeckle_midal(intensity, 2.0, solver=solver))
    assert difference_db(default, converged).mean() < difference_db(mulog_settings, converged).mean()


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_keeps_the_mean_of_flat_ground(solver: str) -> None:
    intensity = (0.05 * np.random.default_rng(5).gamma(LOOKS, 1 / LOOKS, (160, 160))).astype('float32')
    result = despeckle_midal(intensity, LOOKS, solver=solver)
    assert abs(result.mean() / 0.05 - 1) < 0.03
    assert result.std() < 0.3 * intensity.std()


def test_nodata_is_restored() -> None:
    intensity = speckle((120, 100), seed=6)
    intensity[90:] = np.nan
    valid = np.isfinite(intensity)
    settings: dict[str, Any] = {'admm_iter': 3, 'newton_iter': 3, **SWEEPS}
    expected = mulog(fill_nearest(intensity, valid), LOOKS, weight=0.2, **settings)
    result = despeckle_midal(intensity, LOOKS, solver='admm', warm_start=False, **settings)
    assert np.array_equal(np.isnan(result), ~valid)
    assert difference_db(result, expected)[valid].max() < 1e-3


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_nodata_mask_survives_blocks(solver: str) -> None:
    intensity = speckle((200, 200), seed=7)
    rows, cols = np.mgrid[:200, :200]
    intensity[np.hypot(rows - 60, cols - 140) < 45] = np.nan
    result = despeckle_midal(intensity, LOOKS, solver=solver, block_size=64, halo=16)
    assert np.array_equal(np.isnan(result), np.isnan(intensity))
    assert (result[np.isfinite(intensity)] > 0).all()


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_thread_count_does_not_change_the_result(solver: str) -> None:
    intensity = speckle((200, 180), seed=10)
    one = despeckle_midal(intensity, LOOKS, solver=solver, block_size=64, n_threads=1)
    assert np.array_equal(one, despeckle_midal(intensity, LOOKS, solver=solver, block_size=64, n_threads=4))


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_all_nodata_stays_nodata(solver: str) -> None:
    assert np.isnan(despeckle_midal(np.full((40, 40), np.nan, 'float32'), LOOKS, solver=solver)).all()


@pytest.mark.parametrize('solver', ['admm', 'direct'])
def test_blocks_stay_close_to_the_whole_image(solver: str) -> None:
    intensity = speckle((300, 300), seed=8)
    whole = despeckle_midal(intensity, LOOKS, solver=solver, block_size=None)
    blocked = despeckle_midal(intensity, LOOKS, solver=solver, block_size=128, halo=64)
    assert np.median(difference_db(blocked, whole)) < 0.05


@pytest.mark.parametrize(
    'bad',
    [
        {'looks': 0.0},
        {'looks': 7.0, 'admm_iter': 0},
        {'looks': 7.0, 'clip': (0.0, 1.0)},
        {'looks': 7.0, 'solver': 'tv'},
        {'looks': 7.0, 'solver': 'bm3d'},
    ],
)
def test_rejects_bad_parameters(bad: dict) -> None:
    with pytest.raises(ValueError, match='must'):
        despeckle_midal(speckle((16, 16)), **bad)


def test_direct_is_the_default_solver() -> None:
    intensity = speckle((64, 80), seed=11)
    assert np.array_equal(despeckle_midal(intensity, LOOKS), despeckle_midal(intensity, LOOKS, solver='direct'))
