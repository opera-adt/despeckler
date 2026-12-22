import numpy as np


def to_db(intensity: np.ndarray) -> np.ndarray:
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10 * np.log10(intensity)


def speckled_scene(size: int, looks: float, seed: int = 0, tile: int = 96) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[:size, :size]
    disc = np.hypot(cols - size / 2, rows - size / 2) < size / 4
    truth = (0.05 + 0.2 * ((cols // tile + rows // tile) % 2) + 0.1 * disc).astype('float32')
    return truth, (truth * rng.gamma(looks, 1 / looks, truth.shape)).astype('float32')


def window_tiles(image: np.ndarray, window: int) -> np.ndarray:
    rows, cols = (size // window * window for size in image.shape)
    tiles = image[:rows, :cols].reshape(rows // window, window, cols // window, window)
    return tiles.swapaxes(1, 2).reshape(-1, window**2)


def flat_window_enl(
    intensity: np.ndarray, smooth: np.ndarray, window: int = 15, quantile: float = 0.05, min_db: float = -18.0
) -> np.ndarray:
    noisy, flat = window_tiles(intensity, window), window_tiles(smooth, window)
    usable = (np.isfinite(noisy) & (noisy > 0)).all(axis=1)
    noisy, flat = noisy[usable], flat[usable]
    bright = to_db(flat.mean(axis=1)) > min_db
    noisy, flat = noisy[bright], flat[bright]
    flattest = np.argsort(flat.std(axis=1) / flat.mean(axis=1))[: max(int(quantile * len(noisy)), 1)]
    return noisy[flattest].mean(axis=1) ** 2 / noisy[flattest].var(axis=1, ddof=1)


def estimate_looks(intensity: np.ndarray, smooth: np.ndarray, **flat: float) -> float:
    return float(np.median(flat_window_enl(intensity, smooth, **flat)))


def ratio_stats(noisy: np.ndarray, despeckled: np.ndarray, looks: float) -> dict:
    ratio = (noisy / despeckled)[np.isfinite(noisy) & np.isfinite(despeckled) & (noisy > 0)]
    enl = ratio.mean() ** 2 / ratio.var()
    return {
        'power bias (dB)': round(float(-to_db(ratio.mean())), 3),
        'ENL of ratio / looks': round(float(enl / looks), 2),
    }


def difference_stats(first: np.ndarray, second: np.ndarray) -> dict:
    difference = np.abs(to_db(first / second))
    return {
        'median |difference| (dB)': round(float(np.nanmedian(difference)), 4),
        '99.9th percentile (dB)': round(float(np.nanpercentile(difference, 99.9)), 4),
        'max (dB)': round(float(np.nanmax(difference)), 4),
    }
