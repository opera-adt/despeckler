import numpy as np
import pytest

from despeckler import despeckle_homomorphic, estimate_looks, flat_window_enl


def checkerboard(looks: float, seed: int = 0, size: int = 600, tile: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[:size, :size]
    truth = (0.05 + 0.2 * ((rows // tile + cols // tile) % 2)).astype('float32')
    return truth, (truth * rng.gamma(looks, 1 / looks, truth.shape)).astype('float32')


@pytest.mark.parametrize('looks', [1.0, 3.0, 8.0])
def test_recovers_the_looks_of_gamma_speckle_given_the_truth(looks: float) -> None:
    truth, noisy = checkerboard(looks)
    assert estimate_looks(noisy, truth) == pytest.approx(looks, rel=0.1)


@pytest.mark.parametrize('looks', [3.0, 8.0])
def test_recovers_the_looks_from_a_first_despeckling_pass(looks: float) -> None:
    _, noisy = checkerboard(looks, seed=1)
    assert estimate_looks(noisy, despeckle_homomorphic(noisy)) == pytest.approx(looks, rel=0.15)


def test_skips_windows_with_nodata_and_dark_windows() -> None:
    truth, noisy = checkerboard(4.0, seed=2)
    noisy[:300] = np.nan
    truth[:, :300] = 1e-3
    enl = flat_window_enl(noisy, truth, window=15, quantile=1.0)
    assert enl.size == (300 // 15) * (300 // 15)


def test_raises_when_no_window_is_usable() -> None:
    truth, noisy = checkerboard(4.0)
    with pytest.raises(ValueError, match='no 15 x 15 window'):
        estimate_looks(noisy, truth * 1e-3)
