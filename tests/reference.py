from collections.abc import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import polygamma
from skimage.restoration import denoise_tv_bregman


def speckle(shape: tuple[int, int], seed: int = 0, looks: float = 7.0, tile: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    truth = 0.05 + 0.2 * ((rows // tile + cols // tile) % 2)
    return (truth * rng.gamma(looks, 1 / looks, shape)).astype('float32')


def to_db(intensity: np.ndarray) -> np.ndarray:
    return (10 * np.log10(intensity)).astype('float32')


def fill_nearest(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all() or not valid.any():
        return x
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return x[tuple(nearest)]


def beta(looks: float) -> float:
    return (1.0 + 2.0 / looks) / float(polygamma(1, looks))


def mulog(
    intensity: np.ndarray, looks: float, weight: float, admm_iter: int = 6, newton_iter: int = 3, **tv: float
) -> np.ndarray:
    scale = beta(looks)
    x = np.log(intensity)
    u = np.zeros_like(x)
    for _ in range(admm_iter):
        z = denoise_tv_bregman(x + u, weight=scale * weight, **tv)
        for _ in range(newton_iter):
            pull = looks * intensity * np.exp(-x)
            x = x - (looks - pull + scale * (x - (z - u))) / (pull + scale)
        u = u + x - z
    return np.exp(z)


def homomorphic(
    intensity: np.ndarray, weight: float, clip: tuple[float, float] = (1e-7, np.inf), **tv: float
) -> np.ndarray:
    valid = np.isfinite(intensity)
    filled = fill_nearest(np.clip(intensity, *clip), valid)
    solved = np.power(10, denoise_tv_bregman(to_db(filled), weight=weight, **tv) / 10)
    return np.where(valid, np.clip(solved, *clip), np.nan).astype('float32')


def tv_blocks(x: np.ndarray, solve: Callable[[np.ndarray], np.ndarray], block: int, halo: int) -> np.ndarray:
    out = np.full(x.shape, np.nan, 'float32')

    def one(start: tuple[int, int]) -> None:
        i, j = start
        i0, j0 = max(i - halo, 0), max(j - halo, 0)
        solved = solve(x[i0 : i + block + halo, j0 : j + block + halo])
        out[i : i + block, j : j + block] = solved[i - i0 : i - i0 + block, j - j0 : j - j0 + block]

    starts = [(i, j) for i in range(0, x.shape[0], block) for j in range(0, x.shape[1], block)]
    list(map(one, starts))
    return out


def mulog_bm3d(
    intensity: np.ndarray, looks: float, sigma_scale: float = 1.0, admm_iter: int = 6, newton_iter: int = 3, **bm3d: int
) -> np.ndarray:
    from bm3dornl import bm3d_ring_artifact_removal

    scale = beta(looks)
    sigma = sigma_scale / np.sqrt(scale)
    x = np.log(intensity)
    u = np.zeros_like(x)
    for _ in range(admm_iter):
        v = (x + u).astype('float32')
        spread = float(v.max() - v.min())
        z = bm3d_ring_artifact_removal(v, mode='generic', sigma_random=sigma / spread, **bm3d)
        for _ in range(newton_iter):
            pull = looks * intensity * np.exp(-x)
            x = x - (looks - pull + scale * (x - (z - u))) / (pull + scale)
        u = u + x - z
    return np.exp(z)


def direct(
    intensity: np.ndarray, looks: float, weight: float, max_num_iter: int = 100, eps: float = 1e-3
) -> np.ndarray:
    coupling = 2 * beta(looks)
    lam = coupling * weight
    rows, cols = intensity.shape
    x = np.zeros((rows + 2, cols + 2))
    x[1:-1, 1:-1] = np.log(intensity)
    dx, dy, bx, by = (np.zeros_like(x) for _ in range(4))
    for _ in range(max_num_iter):
        x[1:-1, 0], x[1:-1, -1] = x[1:-1, min(2, cols)], x[1:-1, cols]
        x[0, 1:-1], x[-1, 1:-1] = x[min(2, rows), 1:-1], x[rows, 1:-1]
        squared_change = 0.0
        for r in range(1, rows + 1):
            for c in range(1, cols + 1):
                old = x[r, c]
                ux, uy = x[r, c + 1] - old, x[r + 1, c] - old
                neighbours = x[r + 1, c] + x[r - 1, c] + x[r, c + 1] + x[r, c - 1]
                split = (
                    dx[r, c - 1]
                    - dx[r, c]
                    + dy[r - 1, c]
                    - dy[r, c]
                    - bx[r, c - 1]
                    + bx[r, c]
                    - by[r - 1, c]
                    + by[r, c]
                )
                pull = looks * intensity[r - 1, c - 1] * np.exp(-old)
                x[r, c] = old - (looks - pull + coupling * (4 * old - neighbours - split)) / (pull + 4 * coupling)
                squared_change += (x[r, c] - old) ** 2
                tx, ty = ux + bx[r, c], uy + by[r, c]
                magnitude = np.hypot(tx, ty) * lam
                dx[r, c], dy[r, c] = magnitude / (magnitude + 1) * tx, magnitude / (magnitude + 1) * ty
                bx[r, c] += ux - dx[r, c]
                by[r, c] += uy - dy[r, c]
        if np.sqrt(squared_change / intensity.size) <= eps:
            break
    return np.exp(x[1:-1, 1:-1])
