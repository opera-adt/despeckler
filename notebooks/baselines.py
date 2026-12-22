from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import polygamma
from skimage.restoration import denoise_tv_bregman

from speckle import to_db


def fill_nearest(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all() or not valid.any():
        return image
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return image[tuple(nearest)]


def skimage_homomorphic(intensity: np.ndarray, weight: float, floor: float = 1e-7) -> np.ndarray:
    valid = np.isfinite(intensity)
    filled = fill_nearest(np.clip(intensity, floor, None), valid)
    solved = 10 ** (denoise_tv_bregman(to_db(filled).astype('float32'), weight=weight) / 10)
    return np.where(valid, solved, np.nan).astype('float32')


def mulog(intensity: np.ndarray, looks: float, weight: float, admm_iter: int = 6, newton_iter: int = 3) -> np.ndarray:
    beta = (1.0 + 2.0 / looks) / float(polygamma(1, looks))
    x = np.log(intensity)
    u = np.zeros_like(x)
    for _ in range(admm_iter):
        z = denoise_tv_bregman(x + u, weight=beta * weight)
        for _ in range(newton_iter):
            pull = looks * intensity * np.exp(-x)
            x = x - (looks - pull + beta * (x - (z - u))) / (pull + beta)
        u = u + x - z
    return np.exp(z)


def tv_blocks(image: np.ndarray, solve: Callable, threads: int, block: int = 1024, halo: int = 64) -> np.ndarray:
    out = np.full(image.shape, np.nan, 'float32')

    def solve_one(start: tuple[int, int]) -> None:
        row, col = start
        top, left = max(row - halo, 0), max(col - halo, 0)
        solved = solve(image[top : row + block + halo, left : col + block + halo])
        out[row : row + block, col : col + block] = solved[row - top : row - top + block, col - left : col - left + block]

    starts = [(row, col) for row in range(0, image.shape[0], block) for col in range(0, image.shape[1], block)]
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(solve_one, starts))
    return out


def mulog_blocks(intensity: np.ndarray, looks: float, weight: float, threads: int, floor: float = 1e-7) -> np.ndarray:
    valid = np.isfinite(intensity)
    filled = fill_nearest(np.clip(intensity, floor, None), valid)
    solved = tv_blocks(filled, lambda window: mulog(window, looks, weight), threads)
    return np.where(valid, solved, np.nan).astype('float32')
