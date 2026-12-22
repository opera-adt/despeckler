import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def timed(function: Callable[[], np.ndarray]) -> tuple[float, np.ndarray]:
    start = time.perf_counter()
    result = function()
    return time.perf_counter() - start, result


def write_raster(path: Path, size: int, looks: float, band: int = 1024) -> Path:
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(size, size))
    cols = np.arange(size)
    for start in range(0, size, band):
        rows = np.arange(start, min(start + band, size))[:, None]
        truth = 0.05 + 0.2 * ((cols // 96 + rows // 96) % 2)
        out[start : start + len(rows)] = truth * rng.gamma(looks, 1 / looks, truth.shape)
    out.flush()
    return path


def peak_rss_gb(statement: str, raster_path: Path) -> float:
    script = (
        'import resource, sys, numpy as np, despeckler, baselines\n'
        f'raster = np.load({str(raster_path)!r})\n'
        f'{statement}\n'
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))"
    )
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
    return int(done.stdout.split()[-1]) / 1e9
