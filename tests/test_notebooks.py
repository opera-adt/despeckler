from pathlib import Path

import pytest


SMALL_BENCHMARK = {
    'REPEATS': 1,
    'BLOCK': 256,
    'THREADS': [1, 2],
    'BLOCKS_IN_FLIGHT': 2,
    'SOLVER_BLOCK': 128,
    'SOLVER_LOOKS': [7.0],
    'RASTER': 1024,
    'BIG_RASTER': 1536,
    'RASTER_THREADS': [1, 2],
    'REFERENCE_THREADS': 2,
    'SEAM_SIZE': 512,
    'SEAM_BLOCK': 128,
}
NOTEBOOKS = {
    '0_basic_demo.ipynb': {},
    '1_rtc_s1.ipynb': {},
    '2_nisar_gcov.ipynb': {},
    '3_benchmark.ipynb': SMALL_BENCHMARK,
    '4_tile_application.ipynb': {},
}


@pytest.mark.notebook
@pytest.mark.parametrize('name', NOTEBOOKS)
def test_notebook_runs(name: str, notebooks_dir: Path, tmp_path: Path) -> None:
    import papermill

    parameters = NOTEBOOKS[name] | ({'DATA_DIR': str(tmp_path)} if name.startswith('3') else {})
    papermill.execute_notebook(
        notebooks_dir / name, tmp_path / name, parameters=parameters, cwd=notebooks_dir, kernel_name='python3'
    )
