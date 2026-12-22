import inspect
import json
from pathlib import Path
from types import FunctionType

import numpy as np
import pytest

from despeckler import denoise_tv_bregman, despeckle_bm3d, despeckle_homomorphic, despeckle_midal


rasterio = pytest.importorskip('rasterio')
CliRunner = pytest.importorskip('click.testing').CliRunner
cli = pytest.importorskip('despeckler.cli').cli

FILE_OPTIONS = ('input_file', 'output_file', 'band', 'max_pixels', 'mantissa_bits')
LOSSLESS = ('--mantissa_bits', '23')
COMMANDS: dict[str, tuple[FunctionType, dict[str, float]]] = {
    'run_tv': (denoise_tv_bregman, {}),
    'run_homomorphic': (despeckle_homomorphic, {}),
    'run_midal': (despeckle_midal, {'looks': 4.0}),
    'run_bm3d': (despeckle_bm3d, {'looks': 4.0}),
}


def write_raster(path: Path, image: np.ndarray, nodata: float) -> Path:
    profile = {
        'driver': 'GTiff',
        'width': image.shape[1],
        'height': image.shape[0],
        'count': 1,
        'dtype': 'float32',
        'crs': 'EPSG:32611',
        'transform': rasterio.transform.from_origin(500_000, 4_000_000, 30, 30),
        'nodata': nodata,
    }
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(image.astype('float32'), 1)
    return path


def run(command: str, input_file: Path, output_file: Path, *options: str) -> tuple[int, str]:
    arguments = [command, '--input_file', str(input_file), '--output_file', str(output_file), *options]
    result = CliRunner().invoke(cli, arguments)
    return result.exit_code, result.output


@pytest.mark.parametrize('command', COMMANDS)
def test_writes_what_the_python_api_returns(command: str, rtc_crop: np.ndarray, tmp_path: Path) -> None:
    despeckle, parameters = COMMANDS[command]
    input_file = write_raster(tmp_path / 'input.tif', rtc_crop, np.nan)
    output_file = tmp_path / 'nested' / 'output.tif'
    options = [f'--{name}={value}' for name, value in parameters.items()]
    exit_code, output = run(command, input_file, output_file, *options, *LOSSLESS)
    assert exit_code == 0, output
    assert output.strip() == str(output_file)
    with rasterio.open(input_file) as src, rasterio.open(output_file) as dst:
        assert (dst.crs, dst.transform, dst.shape, dst.dtypes) == (src.crs, src.transform, src.shape, ('float32',))
        assert np.isnan(dst.nodata)
        assert dst.tags(ns='IMAGE_STRUCTURE')['LAYOUT'] == 'COG'
        assert dst.tags()['method'] == f'despeckler.{despeckle.__name__}'
        np.testing.assert_array_equal(dst.read(1), despeckle(rtc_crop, **parameters))


def test_a_finite_nodata_value_is_read_as_nan(rtc_crop: np.ndarray, tmp_path: Path) -> None:
    input_file = write_raster(tmp_path / 'input.tif', np.where(np.isnan(rtc_crop), -9999.0, rtc_crop), -9999.0)
    output_file = tmp_path / 'output.tif'
    exit_code, output = run(
        'run_midal', input_file, output_file, '--looks', '4', '--weight', '0.1', '--solver', 'admm', *LOSSLESS
    )
    assert exit_code == 0, output
    with rasterio.open(output_file) as dst:
        expected = despeckle_midal(rtc_crop, looks=4.0, weight=0.1, solver='admm')
        np.testing.assert_array_equal(dst.read(1), expected)
        assert json.loads(dst.tags()['parameters'])['weight'] == 0.1


def test_a_band_read_in_strips_matches_the_whole_band(rtc_crop: np.ndarray, tmp_path: Path) -> None:
    input_file = write_raster(tmp_path / 'input.tif', rtc_crop, np.nan)
    output_file = tmp_path / 'output.tif'
    strips = ('--block_size', '64', '--max_pixels', str(rtc_crop.size // 3))
    exit_code, output = run('run_midal', input_file, output_file, '--looks', '4', *strips, *LOSSLESS)
    assert exit_code == 0, output
    with rasterio.open(output_file) as dst:
        np.testing.assert_array_equal(dst.read(1), despeckle_midal(rtc_crop, looks=4.0, block_size=64))


@pytest.mark.parametrize('command', COMMANDS)
def test_options_are_the_python_arguments_with_their_defaults(command: str) -> None:
    despeckle, _ = COMMANDS[command]
    arguments = {
        name: None if name == 'looks' else parameter.default
        for name, parameter in inspect.signature(despeckle).parameters.items()
        if name != 'image'
    }
    options = {option.name: option.default for option in cli.commands[command].params}
    assert {name: default for name, default in options.items() if name not in FILE_OPTIONS} == arguments


def test_rejects_a_bad_option_before_reading(tmp_path: Path) -> None:
    output_file = tmp_path / 'output.tif'
    exit_code, output = run('run_midal', tmp_path / 'missing.tif', output_file, '--looks', '0')
    assert exit_code == 2
    assert "Invalid value for '--looks'" in output
    assert not output_file.exists()
