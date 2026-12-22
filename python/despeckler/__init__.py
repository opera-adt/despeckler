from importlib.metadata import version

import numpy as np

from despeckler import _core
from despeckler.looks import estimate_looks, flat_window_enl


__version__ = version('despeckler')

BLOCK_SIZE = 1024
CLIP = (1e-7, np.inf)
UNBOUNDED = (-np.inf, np.inf)
SOLVERS = ('admm', 'direct')


def _check(requirements: dict[str, bool]) -> None:
    unmet = [message for message, met in requirements.items() if not met]
    if unmet:
        raise ValueError('; '.join(unmet))


def _blocks(
    image: np.ndarray, block_size: int | None, halo: int | None, n_threads: int | None
) -> tuple[np.ndarray, int, int]:
    image = np.require(image, dtype=np.float32, requirements=['C', 'A', 'E'])
    if image.ndim != 2:
        raise ValueError(f'image must be 2-D, got {image.ndim}-D')
    block_size = max(*image.shape, 1) if block_size is None else block_size
    halo = block_size // 10 if halo is None else halo
    _check(
        {
            'block_size must be at least 1': block_size >= 1,
            'halo must not be negative': halo >= 0,
            'n_threads must be at least 1': n_threads is None or n_threads >= 1,
        }
    )
    return image, block_size, halo


def _intensity(clip: tuple[float, float], looks: float, admm_iter: int) -> dict[str, bool]:
    return {
        'clip must be an increasing pair that starts above zero': 0 < clip[0] <= clip[1],
        'looks must be positive': looks > 0,
        'admm_iter must be at least 1': admm_iter >= 1,
    }


def _despeckle(
    image: np.ndarray,
    method: str,
    weight: float,
    max_num_iter: int,
    eps: float,
    isotropic: bool,
    block_size: int | None,
    halo: int | None,
    n_threads: int | None,
    clip: tuple[float, float] = UNBOUNDED,
    looks: float = 1.0,
    admm_iter: int = 1,
    newton_iter: int = 1,
    warm_start: bool = False,
) -> np.ndarray:
    image, block_size, halo = _blocks(image, block_size, halo, n_threads)
    _check({'weight must be positive': weight > 0} | ({} if method == 'tv' else _intensity(clip, looks, admm_iter)))
    return _core.despeckle(
        image,
        method,
        weight,
        max_num_iter,
        eps,
        isotropic,
        looks,
        admm_iter,
        newton_iter,
        warm_start,
        clip,
        block_size,
        halo,
        n_threads,
    )


def denoise_tv_bregman(
    image: np.ndarray,
    weight: float = 5.0,
    max_num_iter: int = 100,
    eps: float = 1e-3,
    isotropic: bool = True,
    *,
    block_size: int | None = BLOCK_SIZE,
    halo: int | None = None,
    n_threads: int | None = None,
) -> np.ndarray:
    """Total-variation denoising by split Bregman, as `skimage.restoration.denoise_tv_bregman`.

    Parameters
    ----------
    image : np.ndarray
        2-D image. Converted to float32 if it is not already. Non-finite pixels are nodata: they are
        filled from the nearest valid pixel for the solve and returned as NaN.
    weight : float
        Data-fidelity weight. Smaller values smooth more.
    max_num_iter : int
        Maximum number of sweeps per block.
    eps : float
        Stop a block when the root-mean-square change of one sweep falls to this value.
    isotropic : bool
        Isotropic TV if True, anisotropic otherwise.
    block_size : int or None
        Side of the square blocks solved independently. None solves the whole image as one block,
        which reproduces scikit-image; an image no larger than `block_size` is one block as well.
    halo : int or None
        Pixels of context solved around each block and discarded. None means `block_size // 10`.
    n_threads : int or None
        Threads solving blocks. None uses every core.

    Returns
    -------
    np.ndarray
        Denoised float32 image with the shape of `image`.
    """
    return _despeckle(image, 'tv', weight, max_num_iter, eps, isotropic, block_size, halo, n_threads)


def despeckle_homomorphic(
    image: np.ndarray,
    weight: float = 0.2,
    max_num_iter: int = 100,
    eps: float = 1e-3,
    isotropic: bool = True,
    *,
    clip: tuple[float, float] = CLIP,
    block_size: int | None = BLOCK_SIZE,
    halo: int | None = None,
    n_threads: int | None = None,
) -> np.ndarray:
    """Despeckle SAR intensity by total variation in dB: clip, `10 log10`, TV, `10 ** (x / 10)`.

    Parameters
    ----------
    image : np.ndarray
        2-D backscatter in linear power. Non-finite pixels are nodata and are returned as NaN.
    weight : float
        Data-fidelity weight of the TV solve in dB. Smaller values smooth more. `weight = 1 / reg_param`
        in the convention of distmetrics, so the default is `reg_param = 5`.
    max_num_iter, eps, isotropic, block_size, halo, n_threads
        As in `denoise_tv_bregman`; `eps` is in dB.
    clip : tuple of float
        Range the intensity is clipped to before the log and again on output. The lower bound must be
        positive.

    Returns
    -------
    np.ndarray
        Despeckled float32 intensity in linear power.
    """
    return _despeckle(
        image, 'homomorphic', weight, max_num_iter, eps, isotropic, block_size, halo, n_threads, clip=clip
    )


def despeckle_midal(
    image: np.ndarray,
    looks: float,
    weight: float = 0.2,
    max_num_iter: int = 100,
    eps: float = 1e-3,
    isotropic: bool = True,
    *,
    solver: str = 'direct',
    admm_iter: int = 15,
    newton_iter: int = 1,
    warm_start: bool = True,
    clip: tuple[float, float] = CLIP,
    block_size: int | None = BLOCK_SIZE,
    halo: int | None = None,
    n_threads: int | None = None,
) -> np.ndarray:
    """Despeckle SAR intensity by MIDAL / MuLoG: ADMM with the Gamma likelihood and a TV prior.

    Minimises `looks * sum(x + image * exp(-x)) + TV(x) / weight` over the log intensity `x` [1]_ [2]_.
    Two solvers minimise it. `'direct'` (default) runs split Bregman on the objective itself, taking one
    Newton step on the likelihood inside every TV sweep, and reflects the image border from the current
    estimate. `'admm'` alternates a TV solve at weight `beta * weight`,
    `beta = (1 + 2 / looks) / trigamma(looks)`, with Newton steps on the likelihood, and reflects the
    border from the solver's input as scikit-image does. They converge to the same image away from the
    border, and `'direct'` takes about half the time. At the default stopping rules neither is fully
    converged, so the two differ by a few thousandths of a dB at most pixels and by more around bright
    point targets; lower `eps` to tighten.

    Parameters
    ----------
    image : np.ndarray
        2-D backscatter in linear power. Non-finite pixels are nodata and are returned as NaN.
    looks : float
        Equivalent number of looks of `image`.
    weight : float
        Data-fidelity weight in natural-log units. Smaller values smooth more. `weight = 1 / reg_param`
        in the convention of the MuLoG TV prior, so the default is `reg_param = 5`.
    max_num_iter, eps, isotropic, block_size, halo, n_threads
        As in `denoise_tv_bregman`, applied to each inner TV solve of `'admm'` or to the single loop of
        `'direct'`; `eps` is in natural-log units.
    solver : str
        `'direct'` (default) or `'admm'`.
    admm_iter : int
        ADMM iterations (`'admm'` only).
    newton_iter : int
        Newton steps on the likelihood per ADMM iteration (`'admm'` only).
    warm_start : bool
        Carry the TV solver's state from one ADMM iteration to the next instead of restarting it
        (`'admm'` only). `solver='admm', warm_start=False, admm_iter=6, newton_iter=3` is the MuLoG loop
        with a scikit-image TV prior, sweep for sweep.
    clip : tuple of float
        Range the intensity is clipped to before the log and again on output. The lower bound must be
        positive.

    Returns
    -------
    np.ndarray
        Despeckled float32 intensity in linear power.

    References
    ----------
    .. [1] Bioucas-Dias and Figueiredo, "Multiplicative Noise Removal Using Variable Splitting and
       Constrained Optimization", 2010.
    .. [2] Deledalle et al., "MuLoG: Multi-channel Logarithm with Gaussian denoising", 2017.
    """
    if solver not in SOLVERS:
        raise ValueError(f'solver must be one of {SOLVERS}, got {solver!r}')
    return _despeckle(
        image,
        solver,
        weight,
        max_num_iter,
        eps,
        isotropic,
        block_size,
        halo,
        n_threads,
        clip=clip,
        looks=looks,
        admm_iter=admm_iter,
        newton_iter=newton_iter,
        warm_start=warm_start,
    )


def despeckle_bm3d(
    image: np.ndarray,
    looks: float,
    sigma_scale: float = 1.0,
    *,
    admm_iter: int = 6,
    newton_iter: int = 3,
    patch_size: int = 8,
    step_size: int = 4,
    search_window: int = 24,
    max_matches: int = 16,
    clip: tuple[float, float] = CLIP,
    block_size: int | None = BLOCK_SIZE,
    halo: int | None = None,
    n_threads: int | None = None,
) -> np.ndarray:
    """Despeckle SAR intensity by MuLoG with a BM3D prior.

    The same ADMM loop as `despeckle_midal(solver='admm')`, with the TV solve replaced by BM3D, a
    Gaussian denoiser, run on the log intensity at noise level `sigma_scale / sqrt(beta)`,
    `beta = (1 + 2 / looks) / trigamma(looks)` [1]_ [2]_. BM3D is the `bm3d_core` crate of bm3dornl [3]_
    in its white-noise mode, compiled into this package.

    BM3D places a reference patch every `step_size` pixels, and its result depends on where that grid
    sits. The grid is anchored to the raster, so every block layout uses the same one, and the raster is
    mirrored at its bottom and right edges where needed so that the grid covers every pixel.

    BM3D is not a contraction, so this loop amplifies rounding: results repeat exactly for a fixed
    `n_threads`, and differ by a few hundredths of a dB between thread counts or block layouts.

    Parameters
    ----------
    image : np.ndarray
        2-D backscatter in linear power. Non-finite pixels are nodata and are returned as NaN.
    looks : float
        Equivalent number of looks of `image`.
    sigma_scale : float
        Multiplies the noise level handed to BM3D. Larger values smooth more.
    admm_iter : int
        ADMM iterations, each one BM3D pass.
    newton_iter : int
        Newton steps on the likelihood per ADMM iteration.
    patch_size, step_size, search_window, max_matches : int
        BM3D block matching: patch side, stride between reference patches, search window side and patches
        per group. A smaller `step_size` is slower and smoother.
    clip : tuple of float
        Range the intensity is clipped to before the log and again on output. The lower bound must be
        positive.
    block_size, halo : int or None
        As in `denoise_tv_bregman`. Blocks are solved one after another; BM3D itself uses the threads.
    n_threads : int or None
        Threads BM3D runs on. None uses every core.

    Returns
    -------
    np.ndarray
        Despeckled float32 intensity in linear power.

    References
    ----------
    .. [1] Deledalle et al., "MuLoG: Multi-channel Logarithm with Gaussian denoising", 2017.
    .. [2] Dabov et al., "Image denoising by sparse 3D transform-domain collaborative filtering", 2007.
    .. [3] https://github.com/ornlneutronimaging/bm3dornl
    """
    image, block_size, halo = _blocks(image, block_size, halo, n_threads)
    _check(
        _intensity(clip, looks, admm_iter)
        | {
            'sigma_scale must be positive': sigma_scale > 0,
            'patch_size, step_size, search_window and max_matches must be at least 1': min(
                patch_size, step_size, search_window, max_matches
            )
            >= 1,
        }
    )
    return _core.despeckle_bm3d(
        image,
        looks,
        sigma_scale,
        admm_iter,
        newton_iter,
        patch_size,
        step_size,
        search_window,
        max_matches,
        clip,
        block_size,
        halo,
        n_threads,
    )


__all__ = [
    '__version__',
    'denoise_tv_bregman',
    'despeckle_bm3d',
    'despeckle_homomorphic',
    'despeckle_midal',
    'estimate_looks',
    'flat_window_enl',
]
