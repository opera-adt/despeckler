from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope='session')
def test_dir() -> Path:
    return Path(__file__).parent.resolve()


@pytest.fixture(scope='session')
def notebooks_dir(test_dir: Path) -> Path:
    return test_dir.parent / 'notebooks'


@pytest.fixture(scope='session')
def rtc_crop(test_dir: Path) -> np.ndarray:
    return np.load(test_dir / 'data' / 'rtc_s1_vh_crop.npy')
