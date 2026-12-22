import numpy as np


def _window_tiles(image: np.ndarray, window: int) -> np.ndarray:
    rows, cols = (size // window * window for size in image.shape)
    tiles = image[:rows, :cols].reshape(rows // window, window, cols // window, window)
    return tiles.swapaxes(1, 2).reshape(-1, window**2)


def flat_window_enl(
    intensity: np.ndarray, smooth: np.ndarray, window: int = 15, quantile: float = 0.05, min_db: float = -18.0
) -> np.ndarray:
    """Equivalent number of looks, mean² / variance of `intensity`, in each of its flattest windows.

    The image is cut into `window` × `window` tiles. Tiles with nodata, or whose mean in `smooth` is below
    `min_db`, are dropped. Of the rest, the `quantile` share whose `smooth` values vary least (lowest standard
    deviation / mean) are measured.

    Parameters
    ----------
    intensity : np.ndarray
        2-D backscatter in linear power.
    smooth : np.ndarray
        A despeckled `intensity`, such as `despeckle_homomorphic(intensity)`. It only decides which windows
        are flat; the looks are measured on `intensity`.
    window : int
        Side of the square windows.
    quantile : float
        Share of the usable windows, the flattest, that are measured.
    min_db : float
        Windows darker than this in `smooth` are dropped: noise subtraction lowers their mean and not their
        variance, so they understate the looks.

    Returns
    -------
    np.ndarray
        One estimate per measured window.
    """
    noisy, flat = _window_tiles(intensity, window), _window_tiles(smooth, window)
    usable = (np.isfinite(noisy) & (noisy > 0)).all(axis=1) & (flat.mean(axis=1) > 10 ** (min_db / 10))
    noisy, flat = noisy[usable], flat[usable]
    if not len(noisy):
        raise ValueError(f'no {window} x {window} window is free of nodata and brighter than {min_db} dB')
    flattest = np.argsort(flat.std(axis=1) / flat.mean(axis=1))[: max(int(quantile * len(noisy)), 1)]
    return noisy[flattest].mean(axis=1) ** 2 / noisy[flattest].var(axis=1, ddof=1)


def estimate_looks(
    intensity: np.ndarray, smooth: np.ndarray, window: int = 15, quantile: float = 0.05, min_db: float = -18.0
) -> float:
    """Equivalent number of looks of SAR intensity, the median of `flat_window_enl`.

    On flat ground L-look intensity is Gamma distributed with mean² / variance = L, so L is measured as that
    ratio in the flattest windows. Pass the result as `looks` to `despeckle_midal` or `despeckle_bm3d`.

    Parameters
    ----------
    intensity, smooth, window, quantile, min_db
        As in `flat_window_enl`. `smooth` can be `despeckle_homomorphic(intensity)`, which needs no looks.

    Returns
    -------
    float
        The median of the per-window estimates.
    """
    return float(np.median(flat_window_enl(intensity, smooth, window, quantile, min_db)))
