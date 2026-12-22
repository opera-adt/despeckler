import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from inspect import signature
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import MaskFlags
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.shutil import copy as copy_raster
from rasterio.windows import Window

from despeckler import __version__, denoise_tv_bregman, despeckle_bm3d, despeckle_homomorphic, despeckle_midal
from despeckler.looks import estimate_looks


ROUTINES = {
    'tv': denoise_tv_bregman,
    'homomorphic': despeckle_homomorphic,
    'midal': despeckle_midal,
    'bm3d': despeckle_bm3d,
}
MANTISSA_BITS = 16
MAX_PIXELS = 2**28
LOOKS_WINDOW = 4096
GDAL_ENV = {'GDAL_CACHEMAX': 256}
STAGING = {'driver': 'GTiff', 'tiled': True, 'blockxsize': 512, 'blockysize': 512, 'bigtiff': 'IF_SAFER'}
COG = {
    'driver': 'COG',
    'compress': 'zstd',
    'level': 6,
    'predictor': 3,
    'blocksize': 512,
    'overview_resampling': 'average',
    'bigtiff': 'IF_SAFER',
    'num_threads': 'all_cpus',
}


def round_mantissa(image: np.ndarray, bits: int) -> np.ndarray:
    if not 1 <= bits <= 23:
        raise ValueError(f'bits must be between 1 and 23, got {bits}')
    drop = 23 - bits
    image = np.ascontiguousarray(image, dtype=np.float32)
    integers = image.view(np.uint32).copy()
    integers += np.uint32((1 << drop) >> 1)
    integers &= np.uint32(0xFFFFFFFF << drop & 0xFFFFFFFF)
    rounded = integers.view(np.float32)
    nonfinite = ~np.isfinite(image)
    rounded[nonfinite] = image[nonfinite]
    return rounded


def read_float32(src: DatasetReader, band: int, window: Window | None = None) -> np.ndarray:
    image = src.read(band, window=window, out_dtype='float32')
    flags = src.mask_flag_enums[band - 1]
    if MaskFlags.nodata in flags:
        image[image == src.nodata] = np.nan
    elif MaskFlags.all_valid not in flags:
        image[src.read_masks(band, window=window) == 0] = np.nan
    return image


def read_band(path: Path | str, band: int = 1) -> tuple[np.ndarray, dict]:
    with rasterio.Env(**GDAL_ENV), rasterio.open(path) as src:
        return read_float32(src, band), dict(src.profile)


@contextmanager
def cog_writer(
    path: Path | str, profile: dict, tags: dict | None = None, **creation_options: object
) -> Generator[DatasetWriter, None, None]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging, part = path.with_name(f'{path.stem}.staging.tif'), path.with_name(f'{path.stem}.part.tif')
    grid = {key: profile[key] for key in ('crs', 'transform', 'width', 'height')}
    try:
        with rasterio.Env(**GDAL_ENV):
            with rasterio.open(staging, 'w', **STAGING, **grid, count=1, dtype='float32', nodata=np.nan) as dst:
                yield dst
                dst.update_tags(**{key: str(value) for key, value in (tags or {}).items()})
            copy_raster(staging, part, **(COG | creation_options))
        part.replace(path)
    finally:
        staging.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


def write_cog(
    path: Path | str,
    image: np.ndarray,
    profile: dict,
    tags: dict | None = None,
    mantissa_bits: int = MANTISSA_BITS,
    **creation_options: object,
) -> Path:
    """Write a 2-D image as a float32 Cloud-Optimized GeoTIFF that compresses well.

    The values are rounded to `mantissa_bits` of float32's 23 mantissa bits, then compressed with ZSTD
    (level 6) behind the floating-point predictor, in 512-pixel tiles, with overviews averaged in the
    units of the image. A despeckled image is smooth, but its lowest mantissa bits are solver noise that no
    lossless codec can compress; rounding them away makes the file about a quarter smaller. At 16 bits the
    relative error is at most 2**-17, 3.3e-5 dB, thirty times below the smallest default stopping
    tolerance of the routines (`eps=1e-3` dB in `despeckle_homomorphic`).

    The file is written to a staging GeoTIFF beside `path`, converted to a COG, and renamed to `path`, so
    `path` never holds a partial file.

    Parameters
    ----------
    path : Path or str
        Output file. Its folder is created.
    image : np.ndarray
        2-D image, written as float32 with NaN as nodata.
    profile : dict
        Rasterio profile of the grid: `crs`, `transform`, `width` and `height` are used.
    tags : dict or None
        Metadata written as GeoTIFF tags; values are converted to strings.
    mantissa_bits : int
        Mantissa bits kept, from 1 to 23. 23 is lossless.
    **creation_options
        GDAL COG creation options that replace the defaults above, in lower case, e.g. `overviews='none'`.

    Returns
    -------
    Path
        `path`.
    """
    with cog_writer(path, profile, tags, **creation_options) as dst:
        dst.write(round_mantissa(image, mantissa_bits), 1)
    return Path(path)


def strips(
    height: int, width: int, block_size: int | None, halo: int | None, max_pixels: int
) -> tuple[list[range], int]:
    if block_size is None or height * width <= max_pixels:
        return [range(0, height)], 0
    halo = block_size // 10 if halo is None else halo
    margin = (halo // block_size + 1) * block_size
    rows = max(max_pixels // width - 2 * margin, block_size) // block_size * block_size
    return [range(start, min(start + rows, height)) for start in range(0, height, rows)], margin


def central_looks(src: DatasetReader, band: int, side: int = LOOKS_WINDOW) -> float:
    top, left = max(src.height - side, 0) // 2, max(src.width - side, 0) // 2
    image = read_float32(src, band, Window.from_slices((top, top + side), (left, left + side)))
    return estimate_looks(image, despeckle_homomorphic(image))


def solve_strip(
    src: DatasetReader, band: int, routine: Callable[..., np.ndarray], arguments: dict, rows: range, margin: int
) -> np.ndarray:
    top, bottom = max(rows.start - margin, 0), min(rows.stop + margin, src.height)
    solved = routine(read_float32(src, band, Window.from_slices((top, bottom), (0, src.width))), **arguments)
    return solved[rows.start - top : rows.stop - top]


def despeckle_file(
    src_path: Path | str,
    dst_path: Path | str,
    method: str = 'midal',
    *,
    band: int = 1,
    max_pixels: int = MAX_PIXELS,
    mantissa_bits: int = MANTISSA_BITS,
    **parameters: object,
) -> Path:
    """Despeckle one band of a raster file and write the result as a Cloud-Optimized GeoTIFF.

    The result is the result of calling the routine on the whole band in memory, bit for bit, before the
    rounding of `write_cog`. A band of more than `max_pixels` pixels is read in strips of whole rows. Each
    strip starts on the routine's block grid and is read with enough rows of context above and below that
    every block it keeps sees the same window as in the whole-band call; the context rows are solved and
    discarded. That context is a whole number of blocks, at least one on each side, so a strip of `n` block
    rows solves about `n + 2`, and memory is bounded by the strip rather than the band.

    Parameters
    ----------
    src_path : Path or str
        Raster of backscatter in linear power for `'homomorphic'`, `'midal'` and `'bm3d'`, of anything for
        `'tv'`. Pixels that are non-finite or equal to its nodata value are nodata.
    dst_path : Path or str
        Output COG, float32 with NaN as nodata, on the grid of `src_path`.
    method : str
        `'midal'` (default) for `despeckle_midal`, `'homomorphic'` for `despeckle_homomorphic`, `'bm3d'` for
        `despeckle_bm3d` or `'tv'` for `denoise_tv_bregman`.
    band : int
        Band of `src_path` to despeckle, from 1.
    max_pixels : int
        Pixels of `src_path` read at once, context included; a strip is at least three blocks tall. The
        default, 2**28, is 1 GiB of float32: a 16384 × 16384 band is then one strip, and `'midal'` on 12
        threads peaked at 3.1 GB, as the routine alone does.
    mantissa_bits : int
        As in `write_cog`.
    **parameters
        Arguments of the routine, such as `weight`, `looks`, `clip` or `n_threads`. Those left out take the
        routine's defaults. If the routine takes `looks` and none is given, it is measured with
        `estimate_looks` on the central `LOOKS_WINDOW` × `LOOKS_WINDOW` pixels.

    Returns
    -------
    Path
        `dst_path`. Its tags record the routine, every argument it was called with, `mantissa_bits`, the
        source file name and the despeckler version.
    """
    if method not in ROUTINES:
        raise ValueError(f'method must be one of {tuple(ROUTINES)}, got {method!r}')
    routine = ROUTINES[method]
    bound = signature(routine).bind_partial(**parameters)
    bound.apply_defaults()
    arguments = bound.arguments
    with rasterio.Env(**GDAL_ENV), rasterio.open(src_path) as src:
        if 'looks' in signature(routine).parameters and arguments.get('looks') is None:
            arguments['looks'] = central_looks(src, band)
        spans, margin = strips(src.height, src.width, arguments['block_size'], arguments['halo'], max_pixels)
        tags = {
            'method': f'despeckler.{routine.__name__}',
            'parameters': json.dumps(arguments),
            'mantissa_bits': mantissa_bits,
            'source': Path(src_path).name,
            'despeckler_version': __version__,
        }
        with cog_writer(dst_path, dict(src.profile), tags) as dst:
            [
                dst.write(
                    round_mantissa(solve_strip(src, band, routine, arguments, rows, margin), mantissa_bits),
                    1,
                    window=Window.from_slices((rows.start, rows.stop), (0, src.width)),
                )
                for rows in spans
            ]
    return Path(dst_path)
