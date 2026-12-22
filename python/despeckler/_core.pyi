import numpy as np
import numpy.typing as npt

def despeckle(
    image: npt.NDArray[np.float32],
    method: str,
    weight: float,
    max_num_iter: int,
    eps: float,
    isotropic: bool,
    looks: float,
    admm_iter: int,
    newton_iter: int,
    warm_start: bool,
    clip: tuple[float, float],
    block_size: int,
    halo: int,
    n_threads: int | None,
) -> npt.NDArray[np.float32]: ...
def despeckle_bm3d(
    image: npt.NDArray[np.float32],
    looks: float,
    sigma_scale: float,
    admm_iter: int,
    newton_iter: int,
    patch_size: int,
    step_size: int,
    search_window: int,
    max_matches: int,
    clip: tuple[float, float],
    block_size: int,
    halo: int,
    n_threads: int | None,
) -> npt.NDArray[np.float32]: ...
