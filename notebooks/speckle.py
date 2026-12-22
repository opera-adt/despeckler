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
