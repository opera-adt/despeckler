import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from despeckler import denoise_tv_bregman, despeckle_bm3d, despeckle_homomorphic, despeckle_midal, estimate_looks
from reference import speckle


rasterio = pytest.importorskip('rasterio')
rio_tools = pytest.importorskip('despeckler.rio_tools')
GDAL_VERSION = tuple(int(part) for part in rasterio.__gdal_version__.split('.')[:2])

ROUTINES: dict[str, tuple[str, Callable, dict[str, Any]]] = {
    'tv': ('tv', denoise_tv_bregman, {'weight': 5.0}),
    'homomorphic': ('homomorphic', despeckle_homomorphic, {}),
    'midal direct': ('midal', despeckle_midal, {'looks': 7.7}),
    'midal admm': ('midal', despeckle_midal, {'looks': 7.7, 'solver': 'admm'}),
    'bm3d': ('bm3d', despeckle_bm3d, {'looks': 7.7}),
}


def write_tif(path: Path, image: np.ndarray, nodata: float | None = np.nan) -> Path:
    profile = {
        'driver': 'GTiff',
        'width': image.shape[1],
        'height': image.shape[0],
        'count': 1,
        'dtype': 'float32',
        'crs': 'EPSG:32615',
        'transform': rasterio.transform.from_origin(600_000, 3_300_000, 10, 10),
        'nodata': nodata,
    }
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(image.astype('float32'), 1)
    return path


def round_mantissa(image: np.ndarray, bits: int) -> np.ndarray:
    return rio_tools.round_mantissa(image, bits)


@pytest.mark.parametrize('bits', [10, 16, 22])
def test_rounding_keeps_the_relative_error_within_half_a_unit(bits: int) -> None:
    image = np.random.default_rng(0).lognormal(-3, 2, (200, 300)).astype('float32')
    rounded = round_mantissa(image, bits)
    assert np.abs(rounded.astype('float64') / image - 1).max() <= 2.0 ** -(bits + 1)
    assert (rounded.view(np.uint32) & np.uint32((1 << (23 - bits)) - 1) == 0).all()


@pytest.mark.parametrize('bits', [10, 16])
def test_rounding_is_unbiased_when_ties_are_rare(bits: int) -> None:
    image = np.random.default_rng(1).lognormal(-3, 2, (200, 300)).astype('float32')
    bias = np.mean(round_mantissa(image, bits).astype('float64') / image - 1)
    assert abs(bias) < 2.0 ** -(bits + 1) / 20


def test_rounding_keeps_nodata_and_infinities_and_23_bits_is_lossless() -> None:
    odd_nan = np.array([0x7FFFFFFF, 0xFFFFFFFF], dtype=np.uint32).view(np.float32)
    image = np.array([[np.nan, np.inf, -np.inf, *odd_nan, 0.0, 1.0, 3.14159]], dtype='float32')
    rounded = round_mantissa(image, 4)
    assert np.isnan(rounded[0, [0, 3, 4]]).all()
    assert rounded[0, 1] == np.inf and rounded[0, 2] == -np.inf
    assert np.array_equal(round_mantissa(image, 23), image, equal_nan=True)
    assert np.array_equal(image[0, :3], np.array([np.nan, np.inf, -np.inf], dtype='float32'), equal_nan=True)
    with pytest.raises(ValueError, match='bits must be between 1 and 23'):
        round_mantissa(image, 0)


def test_write_cog_is_a_compressed_cog_with_average_overviews_and_tags(tmp_path: Path) -> None:
    """Write a 1100 x 1300 COG and check its layout, compression, overviews, nodata, tags and values.

    GDAL records how overviews were resampled, as `OVERVIEW_RESAMPLING` in the `IMAGE_STRUCTURE` tags, from 3.12
    on. Older GDAL builds the same overviews but writes no such tag, so the tag is checked only on 3.12 and later.
    This matters for `pip install "despeckler[io]"` on Python 3.11. There the newest rasterio is 1.4.4, whose
    wheels bundle GDAL 3.10.3, and the COG has the overviews [2, 4] and no tag. rasterio 1.5.0, 1.5.1 and 1.5.2
    (GDAL 3.12.1, 3.12.4 and 3.12.2) write `AVERAGE`. conda-forge's rasterio 1.4.4 links GDAL 3.12, so the pixi
    environments all have the tag.
    """
    image = speckle((1100, 1300))
    image[:100] = np.nan
    profile = {'crs': 'EPSG:32615', 'transform': rasterio.transform.from_origin(0, 0, 10, 10)}
    path = rio_tools.write_cog(tmp_path / 'out.tif', image, profile | {'height': 1100, 'width': 1300}, {'weight': 0.2})
    with rasterio.open(path) as src:
        structure = src.tags(ns='IMAGE_STRUCTURE')
        assert (structure['LAYOUT'], structure['COMPRESSION'], structure['PREDICTOR']) == ('COG', 'ZSTD', '3')
        assert src.overviews(1) == [2, 4]
        if GDAL_VERSION >= (3, 12):
            assert structure['OVERVIEW_RESAMPLING'] == 'AVERAGE'
        assert src.block_shapes == [(512, 512)]
        assert np.isnan(src.nodata)
        assert src.tags()['weight'] == '0.2'
        assert np.array_equal(src.read(1), round_mantissa(image, 16), equal_nan=True)
    assert sorted(path.name for path in tmp_path.iterdir()) == ['out.tif']


def test_rounding_makes_a_smooth_image_smaller(tmp_path: Path) -> None:
    image = despeckle_homomorphic(speckle((600, 600)))
    profile = {'crs': 'EPSG:32615', 'transform': rasterio.transform.from_origin(0, 0, 10, 10), 'height': 600}
    profile['width'] = 600
    lossless = rio_tools.write_cog(tmp_path / 'lossless.tif', image, profile, mantissa_bits=23)
    rounded = rio_tools.write_cog(tmp_path / 'rounded.tif', image, profile)
    assert rounded.stat().st_size < 0.85 * lossless.stat().st_size


def test_a_failed_write_leaves_no_file(tmp_path: Path) -> None:
    profile = {'crs': 'EPSG:32615', 'transform': rasterio.transform.from_origin(0, 0, 10, 10), 'height': 8, 'width': 8}
    with pytest.raises(RuntimeError), rio_tools.cog_writer(tmp_path / 'out.tif', profile):
        raise RuntimeError
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ('height', 'width', 'block_size', 'halo', 'max_pixels'),
    [(1000, 300, 64, None, 300 * 400), (1000, 300, 64, 100, 300 * 600), (1000, 300, 64, None, 10), (65, 7, 8, 3, 140)],
)
def test_strips_tile_the_rows_and_start_on_the_block_grid(
    height: int, width: int, block_size: int, halo: int | None, max_pixels: int
) -> None:
    spans, margin = rio_tools.strips(height, width, block_size, halo, max_pixels)
    assert [row for rows in spans for row in rows] == list(range(height))
    assert all(rows.start % block_size == 0 and len(rows) % block_size in (0, height % block_size) for rows in spans)
    assert margin % block_size == 0 and margin > (block_size // 10 if halo is None else halo)
    assert len(spans) > 1
    rows_read = max(min(rows.stop + margin, height) - max(rows.start - margin, 0) for rows in spans)
    assert rows_read * width <= max(max_pixels, (2 * margin + block_size) * width)


def test_a_band_that_fits_or_one_block_is_one_strip() -> None:
    assert rio_tools.strips(100, 100, 32, None, 10_000) == ([range(0, 100)], 0)
    assert rio_tools.strips(100, 100, None, None, 10) == ([range(0, 100)], 0)


@pytest.mark.parametrize('name', ROUTINES)
@pytest.mark.parametrize(('block_size', 'halo'), [(32, None), (32, 40)])
def test_strips_reproduce_the_in_memory_result_bit_for_bit(
    name: str, block_size: int, halo: int | None, rtc_crop: np.ndarray, tmp_path: Path
) -> None:
    method, routine, defaults = ROUTINES[name]
    parameters: dict[str, Any] = defaults | {'block_size': block_size, 'halo': halo}
    src = write_tif(tmp_path / 'in.tif', rtc_crop)
    max_pixels = rtc_crop.shape[1] * 4 * block_size
    spans, _ = rio_tools.strips(*rtc_crop.shape, block_size, halo, max_pixels)
    assert len(spans) >= 3
    out = rio_tools.despeckle_file(src, tmp_path / 'out.tif', method, max_pixels=max_pixels, **parameters)
    expected = round_mantissa(routine(rtc_crop, **parameters), 16)
    assert np.array_equal(rio_tools.read_band(out)[0], expected, equal_nan=True)


def test_looks_are_measured_when_omitted_and_every_argument_is_tagged(tmp_path: Path) -> None:
    image = speckle((300, 400), looks=5.0, tile=40)
    src = write_tif(tmp_path / 'in.tif', image)
    out = rio_tools.despeckle_file(src, tmp_path / 'out.tif', weight=0.3, mantissa_bits=20)
    with rasterio.open(src) as source, rasterio.open(out) as dst:
        tags = dst.tags()
        assert (dst.crs, dst.transform, dst.shape) == (source.crs, source.transform, source.shape)
    parameters = json.loads(tags['parameters'])
    assert parameters['looks'] == estimate_looks(image, despeckle_homomorphic(image))
    assert parameters['looks'] == pytest.approx(5.0, rel=0.2)
    assert {key: parameters[key] for key in ('weight', 'solver', 'block_size', 'halo')} == {
        'weight': 0.3,
        'solver': 'direct',
        'block_size': 1024,
        'halo': None,
    }
    assert (tags['method'], tags['mantissa_bits'], tags['source']) == ('despeckler.despeckle_midal', '20', 'in.tif')


def test_a_finite_nodata_value_becomes_nan(rtc_crop: np.ndarray, tmp_path: Path) -> None:
    src = write_tif(tmp_path / 'in.tif', np.where(np.isnan(rtc_crop), 0.0, rtc_crop), nodata=0.0)
    image, _ = rio_tools.read_band(src)
    assert np.array_equal(np.isnan(image), np.isnan(rtc_crop))
    out = rio_tools.despeckle_file(src, tmp_path / 'out.tif', 'homomorphic', mantissa_bits=23)
    assert np.array_equal(rio_tools.read_band(out)[0], despeckle_homomorphic(rtc_crop), equal_nan=True)


def test_an_internal_mask_becomes_nan(tmp_path: Path) -> None:
    image = speckle((64, 80))
    valid = np.ones(image.shape, bool)
    valid[10:30, 5:50] = False
    src = write_tif(tmp_path / 'in.tif', image, nodata=None)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(src, 'r+') as dst:
        dst.write_mask(valid)
    masked, _ = rio_tools.read_band(src)
    assert np.array_equal(np.isnan(masked), ~valid)
    assert np.array_equal(masked[valid], image[valid])


def test_rejects_an_unknown_method_or_argument(rtc_crop: np.ndarray, tmp_path: Path) -> None:
    src = write_tif(tmp_path / 'in.tif', rtc_crop)
    with pytest.raises(ValueError, match='method must be one of'):
        rio_tools.despeckle_file(src, tmp_path / 'out.tif', 'lee')
    with pytest.raises(TypeError, match='weight'):
        rio_tools.despeckle_file(src, tmp_path / 'out.tif', 'bm3d', looks=4.0, weight=0.2)
    assert not (tmp_path / 'out.tif').exists()
