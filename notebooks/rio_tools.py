from collections.abc import Callable
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import Window


COG = {'driver': 'COG', 'compress': 'DEFLATE', 'predictor': 3, 'blocksize': 512}
TILED_GTIFF = {'driver': 'GTiff', 'tiled': True, 'blockxsize': 512, 'blockysize': 512, 'compress': 'deflate', 'predictor': 3}


def download(url: str, out_dir: Path) -> Path:
    path = Path(out_dir) / url.rsplit('/', 1)[-1]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with part.open('wb') as handle:
            [handle.write(chunk) for chunk in response.iter_content(1 << 20)]
    part.replace(path)
    return path


def read_band(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        return src.read(1).astype('float32'), src.profile


def write_cog(path: Path, array: np.ndarray, profile: dict, tags: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = {key: profile[key] for key in ('crs', 'transform', 'width', 'height')}
    with rasterio.open(path, 'w', **COG, **grid, count=1, dtype='float32', nodata=np.nan) as dst:
        dst.write(array.astype('float32'), 1)
        dst.update_tags(**{key: str(value) for key, value in tags.items()})
    return path


def block_origins(shape: tuple[int, int], block_size: int) -> list[tuple[int, int]]:
    return [(row, col) for row in range(0, shape[0], block_size) for col in range(0, shape[1], block_size)]


def despeckle_file(
    src_path: Path, dst_path: Path, despeckle: Callable[[np.ndarray], np.ndarray], tile: int, halo: int
) -> Path:
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as src:
        grid = {'crs': src.crs, 'transform': src.transform, 'width': src.width, 'height': src.height}
        with rasterio.open(dst_path, 'w', **grid, **TILED_GTIFF, count=1, dtype='float32', nodata=np.nan) as dst:
            for row, col in block_origins((src.height, src.width), tile):
                rows, cols = min(tile, src.height - row), min(tile, src.width - col)
                top, left = max(row - halo, 0), max(col - halo, 0)
                bottom, right = min(row + rows + halo, src.height), min(col + cols + halo, src.width)
                window = src.read(1, window=Window(left, top, right - left, bottom - top)).astype('float32')
                solved = despeckle(window)
                core = solved[row - top : row - top + rows, col - left : col - left + cols]
                dst.write(core, 1, window=Window(col, row, cols, rows))
    return dst_path
