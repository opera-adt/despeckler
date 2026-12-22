import numpy as np
import pytest
from skimage.restoration import denoise_tv_bregman as skimage_tv

from despeckler import denoise_tv_bregman
from reference import speckle, to_db


@pytest.mark.parametrize('isotropic', [True, False])
@pytest.mark.parametrize('sweeps', [1, 5, 20])
@pytest.mark.parametrize('shape', [(64, 64), (37, 91), (120, 23)])
@pytest.mark.parametrize('weight', [0.2, 5.0])
def test_matches_skimage_at_equal_sweeps(isotropic: bool, sweeps: int, shape: tuple[int, int], weight: float) -> None:
    image = to_db(speckle(shape))
    expected = skimage_tv(image, weight=weight, max_num_iter=sweeps, eps=0.0, isotropic=isotropic)
    result = denoise_tv_bregman(image, weight=weight, max_num_iter=sweeps, eps=0.0, isotropic=isotropic)
    assert result.dtype == np.float32
    assert result.shape == image.shape
    assert np.abs(result - expected).max() < 1e-4


@pytest.mark.parametrize('isotropic', [True, False])
@pytest.mark.parametrize('weight', [0.2, 5.0])
@pytest.mark.parametrize('domain', ['linear', 'db'])
def test_whole_image_matches_skimage(domain: str, weight: float, isotropic: bool) -> None:
    """Solve the whole image once (no blocks, default stopping rule) and compare with scikit-image.

    Both libraries run the same algorithm in float32 on the same float32 input: the same Gauss-Seidel sweep
    order, the same reflected border, the same shrinkage and Bregman updates, and the same stopping rule (the
    root-mean-square change of one sweep, summed in float64). Only the grouping of the floating-point
    arithmetic differs, in three places in `src/tv.rs`:

    1. scikit-image divides each update by `norm = weight + 4 * lam`. despeckler multiplies by
       `a = lam * (1 / norm)` and `data = weight * (1 / norm)`, computed once per sweep.
    2. despeckler splits each row into passes so that only `u[c] = pre[c] + a * u[c - 1]` is serial. The left
       neighbour is therefore multiplied by `a` and added last, and the other eleven terms of the update are
       summed in a different order. Floating-point addition is not associative.
    3. Isotropic shrinkage is `s * lam * t / (s * lam + 1)` in scikit-image and `(m / (m + 1)) * t` with
       `m = s * lam` in despeckler. The anisotropic shrinkage gives bit-identical results.

    The C compiler may also fuse multiply-adds in scikit-image's compiled loop, depending on the platform;
    Rust never does.

    Each regrouping moves a pixel by about one float32 ulp, and the error is not amplified from sweep to sweep:
    the update averages the four neighbours and the data with weights that sum to one. Measured on these
    images, the difference is about 1e-7 of the image's peak after one sweep and below 1e-6 after 100
    (2e-5 dB on the dB image). scikit-image's own result moves by the same amount between float32 and
    float64 input.

    The tolerance, 1e-5 of the peak, leaves a factor of ten for other CPUs and compilers. It stays well
    below the change one sweep makes at the default stop (at least 2.7e-4 of the peak on these images), so
    the test also fails if the two libraries stop on different sweeps.
    """
    intensity = speckle((256, 384), seed=11)
    image = intensity if domain == 'linear' else to_db(intensity)
    expected = skimage_tv(image, weight=weight, isotropic=isotropic)
    result = denoise_tv_bregman(image, weight=weight, isotropic=isotropic, block_size=None)
    assert expected.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5 * np.abs(image).max())


def test_smooths_but_keeps_the_mean() -> None:
    image = to_db(speckle((128, 128), seed=2))
    result = denoise_tv_bregman(image, weight=0.2)
    assert result.std() < image.std()
    assert abs(result.mean() - image.mean()) < 0.05


def test_float64_and_strided_input_match_float32() -> None:
    image = to_db(speckle((80, 120), seed=3))
    expected = denoise_tv_bregman(image, weight=0.5)
    assert np.array_equal(denoise_tv_bregman(image.astype('float64'), weight=0.5), expected)
    wide = np.repeat(image, 2, axis=1)
    assert np.array_equal(denoise_tv_bregman(wide[:, ::2], weight=0.5), expected)


def test_input_is_not_modified() -> None:
    image = to_db(speckle((50, 50), seed=4))
    before = image.copy()
    denoise_tv_bregman(image, weight=0.2)
    assert np.array_equal(image, before)


@pytest.mark.parametrize('shape', [(1, 40), (40, 1), (1, 1), (2, 2)])
def test_thin_images_stay_finite(shape: tuple[int, int]) -> None:
    result = denoise_tv_bregman(to_db(speckle(shape, seed=5)), weight=0.2)
    assert result.shape == shape
    assert np.isfinite(result).all()


def test_empty_image_is_returned_empty() -> None:
    assert denoise_tv_bregman(np.zeros((0, 7), 'float32')).shape == (0, 7)


def test_rejects_arrays_that_are_not_2d() -> None:
    with pytest.raises(ValueError, match='2-D'):
        denoise_tv_bregman(np.zeros((3, 4, 5), 'float32'))


@pytest.mark.parametrize('bad', [{'weight': 0.0}, {'block_size': 0}, {'halo': -1}, {'n_threads': 0}])
def test_rejects_bad_parameters(bad: dict) -> None:
    with pytest.raises(ValueError, match='must'):
        denoise_tv_bregman(np.zeros((8, 8), 'float32'), **bad)
