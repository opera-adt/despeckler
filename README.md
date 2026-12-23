# despeckler

[![Tests](https://github.com/opera-adt/despeckler/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/opera-adt/despeckler/actions/workflows/test.yml?query=branch%3Amain)
[![Release to PyPI](https://github.com/opera-adt/despeckler/actions/workflows/pypi-release.yml/badge.svg?event=release)](https://github.com/opera-adt/despeckler/actions/workflows/pypi-release.yml?query=event%3Arelease)
[![PyPI](https://img.shields.io/pypi/v/despeckler.svg)](https://pypi.org/project/despeckler/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/despeckler.svg)](https://anaconda.org/conda-forge/despeckler)

Despeckling of large SAR rasters, one channel at a time: total variation, in dB or with the speckle likelihood
(MIDAL / MuLoG), and BM3D. The solvers are written in Rust; the Python API follows
`skimage.restoration.denoise_tv_bregman`.

<p align="center">
  <img src="assets/nisar_hv_input.png" width="32%" alt="NISAR HV backscatter of the Wax Lake Delta, speckled">
  <img src="assets/nisar_hv_tv.png" width="32%" alt="The same image despeckled with total variation in dB">
  <img src="assets/nisar_hv_bm3d.png" width="32%" alt="The same image despeckled with BM3D">
</p>

NISAR L-band GCOV over the Wax Lake Delta, Louisiana: HV γ⁰ on 24 August 2026, a 6 km window at 10 m, shown
in dB from −30 to −8. Left, the input; middle, total variation in dB, `despeckle_homomorphic(hv, weight=0.2)`;
right, BM3D, `despeckle_bm3d(hv, looks=4.05)`, with the looks measured on the image as in
[`2_nisar_gcov.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/2_nisar_gcov.ipynb).

| call | takes and returns | what it does |
|---|---|---|
| `despeckle_homomorphic(gamma0, weight)` | γ⁰ in linear power | clip, `10 log10`, TV, `10 ** (x / 10)` |
| `despeckle_midal(gamma0, looks, weight)` | γ⁰ in linear power | Gamma likelihood with a TV prior (MIDAL / MuLoG) |
| `despeckle_bm3d(gamma0, looks)` | γ⁰ in linear power | Gamma likelihood with a BM3D prior (MuLoG) |
| `denoise_tv_bregman(image, weight)` | any image, such as γ⁰ in dB, in its own units | Split-Bregman TV, with the arguments and results of scikit-image |

`gamma0` is one band of backscatter in linear power, not dB: the RTC γ⁰ of NISAR GCOV or OPERA RTC-S1 as
delivered. Pass it straight in: the three `despeckle_` routines take the log themselves and return linear
power. Any other intensity in linear power, such as σ⁰ or β⁰, works the same. In the signatures the argument
is named `image`.

All four take a 2-D array, solve it in overlapping blocks, treat non-finite pixels as nodata and return
float32.

### One channel of power at a time

despeckler despeckles one image of backscatter power: the HH or HV γ⁰ of a NISAR GCOV frame, say, or the VV of
an OPERA RTC-S1 burst. It works on the logarithm of that power: dB in `despeckle_homomorphic`, the natural
log in `despeckle_midal` and `despeckle_bm3d`. Each polarization is despeckled on its own, so call it once
per channel. Of a polarimetric covariance matrix it uses only the diagonal terms, each separately, and it
neither reads nor returns the off-diagonal terms.

Other approaches filter the full covariance matrix: the multichannel form of MuLoG, the polarimetric refined
Lee filter, NL-SAR. They smooth all its terms together, so an edge sits in the same place in every channel,
and they return filtered off-diagonal terms for polarimetric decompositions. Use one of those when you need
the polarimetric information. Use despeckler when the power of each channel is what you need.

## Install

Install the prebuilt package from PyPI with [uv](https://docs.astral.sh/uv/), or from conda-forge with
[pixi](https://pixi.sh) or conda. No Rust toolchain is needed:

```bash
uv add despeckler                          # in a uv project
uv pip install despeckler                  # in any virtual environment
pixi add despeckler                        # in a pixi workspace
conda install -c conda-forge despeckler    # in a conda environment
```

The PyPI package's only runtime dependency is numpy. Reading and writing raster files, with
`despeckler.rio_tools` or the [`despeckler` command](#command-line), needs rasterio and click, which the `io`
extra adds: `uv pip install "despeckler[io]"`. The conda-forge package always includes them. Wheels are built
for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x86_64), for Python 3.11 and later.

To get unreleased changes from `main`, install from GitHub instead. That compiles the Rust extension, so it
needs a Rust toolchain ([rustup](https://rustup.rs)):

```bash
uv add "despeckler @ git+https://github.com/opera-adt/despeckler"
uv pip install "despeckler @ git+https://github.com/opera-adt/despeckler"
pixi add --pypi "despeckler @ git+https://github.com/opera-adt/despeckler"
```

To work on despeckler itself, clone it and use the pixi environment (see [Development](#development)).

## Usage

```python
import numpy as np
from despeckler import denoise_tv_bregman, despeckle_bm3d, despeckle_homomorphic, despeckle_midal

smooth_db = denoise_tv_bregman(image_db, weight=0.2)       # any image; here backscatter already in dB
smooth = despeckle_homomorphic(gamma0, weight=0.2)         # linear power in, linear power out
smooth = despeckle_midal(gamma0, looks=7.0, weight=0.2)    # same, with the speckle likelihood
smooth = despeckle_bm3d(gamma0, looks=7.0)                 # speckle likelihood, BM3D instead of TV
```

### Parameters you will set

Each routine has its own strength parameter, and they are on different scales: the same number does not
smooth the same amount in two routines. Defaults are in parentheses.

#### `despeckle_homomorphic`: total variation in dB

- **`weight`** (0.2) is scikit-image's data-fidelity weight, applied in dB: smaller smooths more. It is
  `1 / reg_param` in the convention of distmetrics, so `weight=0.2` is `reg_param=5`.
- **`clip`** (`(1e-7, inf)`) is the range intensity is clipped to before the log and again on output. The
  floor only guards the log, and there is no ceiling.
- **`max_num_iter`** (100) and **`eps`** (1e-3 dB) stop the solve: after that many sweeps, or once the
  root-mean-square change of one sweep falls to `eps`. **`isotropic`** (True) picks isotropic TV.

<p align="center">
  <img src="assets/nisar_hv_tv_weight_0.4.png" width="32%" alt="HV despeckled by TV in dB with weight 0.4">
  <img src="assets/nisar_hv_tv_weight_0.2.png" width="32%" alt="HV despeckled by TV in dB with weight 0.2">
  <img src="assets/nisar_hv_tv_weight_0.1.png" width="32%" alt="HV despeckled by TV in dB with weight 0.1">
</p>

From left to right `weight=0.4`, `0.2` (the default) and `0.1`, that is `reg_param` 2.5, 5 and 10, on the
top-left 3 km of the window at the top. At 0.1 the land becomes flat patches and the thin channels lose
contrast.

#### `despeckle_midal`: total variation with the speckle likelihood

- **`looks`** (required): see [`looks`](#looks).
- **`weight`** (0.2) as in `despeckle_homomorphic`, but in natural-log units, so the same number is not the
  same strength. It is `1 / reg_param` in the convention of the MuLoG TV prior.
- **`solver`** (`'direct'`) picks the solver. **`admm_iter`** (15), **`newton_iter`** (1) and
  **`warm_start`** (True) apply to `solver='admm'` only: see [`despeckle_midal` solvers](#despeckle_midal-solvers).
- **`clip`**, **`max_num_iter`**, **`eps`** and **`isotropic`** as in `despeckle_homomorphic`, with `eps` in
  natural-log units. With `solver='admm'`, `max_num_iter` and `eps` apply to each inner TV solve.

#### `despeckle_bm3d`: BM3D with the speckle likelihood

- **`looks`** (required): see [`looks`](#looks).
- **`sigma_scale`** (1.0) multiplies the noise level BM3D is told to remove, `sigma_scale / sqrt(beta)` with
  `beta = (1 + 2 / looks) / trigamma(looks)`. It runs the other way from `weight`: larger smooths more.
- **`admm_iter`** (6) is the number of BM3D passes, and **`newton_iter`** (3) the number of Newton steps on
  the likelihood after each.
- **`patch_size`** (8), **`step_size`** (4), **`search_window`** (24) and **`max_matches`** (16) set BM3D's
  block matching: the patch side, the stride between reference patches, the side of the search window and
  the number of patches per group. A smaller `step_size` is slower and smoother.
- **`clip`** as in `despeckle_homomorphic`.

<p align="center">
  <img src="assets/nisar_hv_bm3d_sigma_scale_0.5.png" width="32%" alt="HV despeckled by BM3D with sigma_scale 0.5">
  <img src="assets/nisar_hv_bm3d_sigma_scale_1.0.png" width="32%" alt="HV despeckled by BM3D with sigma_scale 1">
  <img src="assets/nisar_hv_bm3d_sigma_scale_2.0.png" width="32%" alt="HV despeckled by BM3D with sigma_scale 2">
</p>

From left to right `sigma_scale=0.5`, `1` (the default) and `2`, with `looks=4.05`, on the same 3 km. At 0.5
a wormy texture is left where the speckle was. At 2 the land is smooth while the thin channels stay sharp.

#### `denoise_tv_bregman`: total variation of any image

- **`weight`** (5.0, the default of scikit-image) as in `despeckle_homomorphic`, but in the units of the
  image, which is denoised as given: there is no log and no `clip`.
- **`max_num_iter`**, **`eps`** and **`isotropic`** as in `despeckle_homomorphic`.

#### `looks`

`despeckle_midal` and `despeckle_bm3d` need the equivalent number of looks of the image. On flat ground,
L-look intensity is Gamma distributed with mean² / variance = L, so `estimate_looks` measures that ratio in
the flattest 15 × 15 windows and returns the median. It picks those windows on a despeckled copy of the
image, which `despeckle_homomorphic` provides without needing the looks:

```python
from despeckler import despeckle_homomorphic, estimate_looks

looks = estimate_looks(gamma0, despeckle_homomorphic(gamma0))
```

#### Every routine

**`block_size`** (1024), **`halo`** (`block_size // 10`) and **`n_threads`** (all cores) control the blocked
solve: see [Overlapping block application](#overlapping-block-application). `block_size=None` solves the
image as one block.

### Nodata

Non-finite pixels are filled from the nearest valid pixel inside each window (see below) for the solve, and
come back as NaN. A window whose block holds no valid pixel is not solved, and its block is NaN.

### Overlapping block application

A large raster is solved as a sliding window:

1. The output is cut into blocks, `block_size` × `block_size` pixels (smaller along the bottom and right
   edges). The blocks do not overlap.
2. Each block is solved inside a window that adds `halo` pixels on every side, cropped where it meets the
   edge of the raster. So the window is `block_size + 2 * halo` pixels on a side, slides in steps of
   `block_size`, and overlaps each neighbour by `2 * halo` pixels.
3. Each window is solved on its own, and only its central block is written to the output. The halo is solved
   and thrown away.

So every output pixel comes from exactly one solve: nothing is averaged or blended where windows overlap. The
halo gives each block the context around it, so a block edge is not a boundary of the solve. At the edge of
the raster the window simply stops, as a whole-image solve does. With the defaults (`block_size=1024`,
`halo=102`) a window is at most 1228 × 1228 pixels, and neighbours share 204 pixels.

A blocked result still differs slightly from a whole-image one, because the halo does not hold all the
context and each window stops on its own convergence test. On the two real scenes in the notebooks the median
difference is 0.002 to 0.003 dB.

Windows are solved in parallel, one per thread, except in `despeckle_bm3d` (see
[below](#despeckle_bm3d)). Memory is the input, the output and a fixed scratch area per thread (about 50 MB
for MIDAL at the default block size). Lower `n_threads` to trade speed for memory.

### `despeckle_midal` solvers

`despeckle_midal` minimises `looks * sum(x + image * exp(-x)) + TV(x) / weight` over the log intensity `x`.
Two solvers minimise it, and converged they give the same image away from the raster edge.

- `solver='direct'` (default) folds a Newton step on the likelihood into every TV sweep, so there is one
  loop. `max_num_iter` and `eps` govern it. At the raster edge it reflects from the current estimate.
- `solver='admm'` alternates a TV solve with Newton steps on the likelihood, and takes about twice as long.
  Its own defaults carry the TV state between iterations and run 15 iterations of 1 Newton step.
  `solver='admm', warm_start=False, admm_iter=6, newton_iter=3` is the MuLoG loop with a scikit-image TV
  prior, sweep for sweep. At the raster edge it reflects from the solver input, as scikit-image does.

At their default stopping rules neither solver is fully converged, so the two differ by a few thousandths of
a dB at most pixels and by more around bright point targets. Lower `eps` to tighten either.

On flat ground the Gamma likelihood has no power bias, unlike averaging in dB. Where texture or point
targets are smoothed away, any smoother loses some power; this library does not calibrate that back.

### `despeckle_bm3d`

The ADMM loop of `despeckle_midal(solver='admm')` with BM3D in place of the TV solve: six passes of BM3D on the log
intensity, each followed by Newton steps on the likelihood. BM3D is the `bm3d_core` crate of
[bm3dornl](https://github.com/ornlneutronimaging/bm3dornl) in its white-noise mode, compiled into the
extension, so there is nothing extra to install. It keeps texture and thin lines that TV flattens, and costs
thirty to forty times as much.

- Blocks are solved one after another, because BM3D already uses every thread inside a block.
- BM3D places a reference patch every `step_size` pixels and its result depends on where that grid sits.
  The grid is anchored to the raster, so the result does not depend on the block layout for that reason.
- BM3D makes discrete choices, so the loop amplifies rounding: results repeat exactly for a fixed layout and
  `n_threads`, and differ by about a hundredth of a dB at the median between layouts or thread counts.

## Command line

The `despeckler` command despeckles one band of a raster file and writes a cloud-optimized GeoTIFF. It needs
rasterio and click, which the `io` extra installs:

```bash
uv add "despeckler[io]"            # in a uv project
uv pip install "despeckler[io]"    # in any virtual environment
pixi add despeckler                # in a pixi workspace: conda-forge's package includes both
```

There is one command per routine:

| command | routine |
|---|---|
| `despeckler run_tv` | `denoise_tv_bregman` |
| `despeckler run_homomorphic` | `despeckle_homomorphic` |
| `despeckler run_midal` | `despeckle_midal` |
| `despeckler run_bm3d` | `despeckle_bm3d` |

```bash
despeckler run_midal --input_file vh.tif --output_file vh_midal.tif
despeckler run_midal --input_file vh.tif --output_file vh_midal.tif --looks 7 --weight 0.1 --solver admm
despeckler run_homomorphic --input_file hv.tif --output_file hv_tv.tif --clip 1e-4 inf --n_threads 4
despeckler run_bm3d --input_file vh.tif --output_file vh_bm3d.tif --looks 7 --sigma_scale 0.75
despeckler run_midal --help
```

Every argument of the routine is an option with the same name and default, so `--weight`, `--clip`,
`--block_size`, `--isotropic/--anisotropic` and `--warm_start/--no_warm_start` mean what they do in Python.
`--help` lists them all. The other options:

- **`--input_file`** is anything rasterio opens, a local file or a URL. **`--band`** (1) picks the band, and
  its nodata value and mask are read as NaN, which the routines treat as nodata. For `run_homomorphic`,
  `run_midal` and `run_bm3d` the band is backscatter in linear power.
- **`--output_file`** is a COG on the grid of the input: float32, NaN for nodata, ZSTD behind the
  floating-point predictor. Its tags record the routine, every argument it was called with, the input file
  name and the despeckler version.
- **`--looks`** can be left out of `run_midal` and `run_bm3d`. It is then measured with `estimate_looks` on
  the central 4096 × 4096 pixels, and the value used is in the tags.
- **`--mantissa_bits`** (16) is how many of float32's 23 mantissa bits are kept. The low bits of a
  despeckled image are solver noise that no codec compresses; dropping them makes the file about a quarter
  smaller, for an error of at most 3.3e-5 dB at 16 bits. 23 is lossless.
- **`--max_pixels`** (2²⁸, 1 GiB of float32) is how much of the band is read at once. A larger band is solved
  in strips of whole rows that line up with the blocks, and the result is the same as solving it whole.

Before that rounding, the output is the array the routine returns for the band, bit for bit. On the RTC-S1 VH
burst of the notebooks (1596 × 3438), `run_midal` with the looks measured (7.7) runs in 2.0 s, start-up
included, and peaks at 0.6 GB.

### From Python

Each command calls `despeckle_file` in `despeckler.rio_tools`, which takes the routine's arguments as
keywords. `write_cog` writes any array to the same kind of COG:

```python
from despeckler import despeckle_midal
from despeckler.rio_tools import despeckle_file, read_band, write_cog

despeckle_file('vh.tif', 'vh_midal.tif', 'midal', weight=0.2)   # looks measured, as on the command line
despeckle_file('hh.tif', 'hh_tv.tif', 'homomorphic', clip=(1e-4, float('inf')), max_pixels=2**26)

gamma0, profile = read_band('vh.tif')                            # float32, nodata and mask as NaN
write_cog('vh_midal.tif', despeckle_midal(gamma0, looks=7.7), profile, tags={'looks': 7.7})
```

The rounding is what makes the file small. On the despeckled NISAR HH window of the notebooks, a lossless
COG is larger than the speckled input it came from (34.6 MB with DEFLATE against 30.3 MB). Changing the
codec barely helps: ZSTD at any level, or LZMA, is within 2 % of that. Keeping 16 mantissa bits brings it to
27.1 MB, and to 18.5 MB without overviews (`write_cog(..., overviews='none')`).

Strips bound memory by the strip, not the band. A 16384 × 16384 band (1.07 GB) is one strip at the default
`max_pixels`, and `despeckle_file` with MIDAL on 12 threads peaks at 3.1 GB, as the routine alone does. At
`max_pixels=2**26` it is eight strips: the peak falls to 2.4 GB, and 1.9 times the rows are solved.

## Measured

On an Apple M2 Max (12 cores) that was also running other jobs, so read the ratios rather than the absolute
numbers. Everything here comes from the notebooks.

| | before | `despeckler` |
|---|---|---|
| one TV sweep, per pixel, one thread | 13.4 ns (scikit-image) | 2.8 ns |
| 8192 × 8192 raster, dB TV | 23.3 s (scikit-image, whole image, 1 thread) | 0.94 s |
| 8192 × 8192 raster, MIDAL | 18.1 s (MuLoG in Python, blocks, 8 threads) | 1.36 s (3.21 s with `solver='admm'`) |
| RTC-S1 burst, VV + VH | 4.34 s (scikit-image dB TV) | dB TV 0.29 s; MIDAL 0.45 s; BM3D 15.6 s |
| NISAR GCOV window, HH + HV | 6.81 s (scikit-image dB TV) | dB TV 0.30 s; MIDAL 0.52 s; BM3D 26.1 s |
| peak memory, 8192 × 8192 (0.27 GB) | 2.59 GB (scikit-image dB TV) | 1.17 GB dB TV, 1.24 GB MIDAL |
| peak memory, 16384 × 16384 (1.07 GB) | | MIDAL 2.85 GB on 12 threads, 2.45 GB on 4 |

The `despeckler` times use all 12 cores. Solved as one block (`block_size=None`), `denoise_tv_bregman` stops on
the same sweep as scikit-image and agrees with it to 1e-6 of the image's peak (2e-5 dB); the test in
`tests/test_tv_bregman.py` explains the float32 rounding behind that difference. Peak memory includes about
0.1 GB of interpreter and imports.

## Notebooks

| notebook | what it shows |
|---|---|
| [`0_basic_demo.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/0_basic_demo.ipynb) | Start here: each routine called once on an RTC-S1 image, with its arguments explained |
| [`1_rtc_s1.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/1_rtc_s1.ipynb) | An OPERA RTC-S1 burst (VV, VH) in depth: looks, every method, ratio images, radiometry, convergence |
| [`2_nisar_gcov.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/2_nisar_gcov.ipynb) | The same on a 29 km window of a NISAR GCOV frame (HH, HV), read as a subset |
| [`3_benchmark.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/3_benchmark.ipynb) | Speed against scikit-image, the MIDAL solvers, threads, memory, seams |
| [`4_tile_application.ipynb`](https://github.com/opera-adt/despeckler/blob/main/notebooks/4_tile_application.ipynb) | Applying the routines to a larger area: blocks, halos, threads, and file-to-file tiling |

The notebooks read and write rasters and measure looks with the library (`despeckler.rio_tools`,
`estimate_looks`). Their plotting, downloads and reference code are in small modules beside them:
`plotting.py`, `downloads.py`, `speckle.py`, `baselines.py` and `benchmark.py`.

The data notebooks need an Earthdata login in `~/.netrc`. The two GCOV notebooks also need `ni_stitcher`
for their first run, which is not on PyPI yet, so it is not in the environment: install it from a local
clone with `pixi run pip install --no-deps -e ../ni-stitcher`.

## Development

[pixi](https://pixi.sh) provides the whole toolchain, Rust included.

```bash
pixi install
pixi run develop      # compile the extension into the environment; re-run after editing src/
pixi run test         # pytest, without the notebook tests
pixi run cargo-test   # Rust unit tests
pixi run lint         # ruff
pixi run typecheck    # ty, against the Rust signatures in python/despeckler/_core.pyi
pixi run clippy
pixi run lab          # JupyterLab
```

- Local builds report version `0.0.0`, the version in `Cargo.toml`. CI builds take theirs from the git tag
  (see [Versions](#versions)).
- The Rust is in `src/`: `tv.rs` (the TV sweep), `midal.rs` (ADMM), `direct.rs` (single-loop MIDAL),
  `bm3d.rs` (the BM3D prior), `fill.rs` (nearest-valid fill), `blocks.rs` (the blocked driver), `lib.rs`
  (the Python binding).
- `bm3dornl`, the Python package of the same BM3D, is in the development environment only so that a test
  can check the compiled-in copy against it.
- `pytest -m notebook` runs the notebooks with papermill; it needs the network.
- The README's images are in `assets/`, linked by relative path so that they show locally and on GitHub. PyPI
  does not resolve relative paths, so `pypi-release.yml` points them at the release tag on GitHub before it
  builds. `assets/` is left out of the sdist.
- On the first of each month, `update-lockfile.yml` re-solves `pixi.lock` within the bounds in `pyproject.toml`
  and opens a pull request listing what moved. Upper bounds (a new major version) are raised by hand.

## Trunk-based development and releasing

`main` is the only long-lived branch (the trunk), and a release is a tag on it.

### Making a change

1. Branch from `main`. Keep the branch short-lived: one change, merged within days, so it never drifts far
   from `main`.
2. Open a pull request into `main`. CI runs ruff, clippy, the Rust tests and the Python tests on Python 3.11
   to 3.14. If the change touches the build (`src/`, `python/`, `tests/`, `Cargo.toml`, `pyproject.toml`),
   CI also builds and tests the release wheels, without publishing them.
3. Merge once CI passes and the change is reviewed. Write the pull request title for a user: it becomes a
   line in the release notes, linked to the pull request, whose description holds the details.

Every merge has passed CI, so `main` is always releasable. A release is then just a choice of commit. There
is no version number to bump and no changelog file: the version comes from the tag and the notes from the
pull request titles.

### Cutting a release

1. On GitHub, draft a new release. In it, create the tag `vX.Y.Z` on `main`, or on the commit you want
   released, and click **Generate release notes**. The notes list the titles of the pull requests merged since
   the last release. `.github/release.yml` leaves out the monthly lockfile updates and pull requests from
   dependabot and pre-commit-ci. Edit the draft if a title needs it.
2. Publish the release. Merging never releases anything; only publishing does. `pypi-release.yml` checks that
   the tag matches the version, points the README's images at the tag, builds and tests a wheel per platform
   and the sdist, publishes them to PyPI and attaches them to the release.

### Versions

setuptools_scm computes the version from the git tags. On the tag `v0.2.0` the version is `0.2.0`. A build
N commits after it is `0.2.0.post1.devN+g<sha>`, so a wheel from an untagged commit can never be mistaken
for a release.

### Patching an older release

A fix always lands on `main` first. If an older release needs it too, branch `release/X.Y` from that
release's tag, cherry-pick the fix from `main`, and publish the next patch tag (`vX.Y.Z+1`) from that branch
instead of `main`. CI runs on `release/*` branches as it does on `main`.

## References

- Bioucas-Dias and Figueiredo, [Multiplicative Noise Removal Using Variable Splitting and Constrained
  Optimization](https://arxiv.org/abs/0912.1845), 2010.
- Deledalle et al., [MuLoG: Multi-channel Logarithm with Gaussian denoising](https://arxiv.org/abs/1704.05335),
  2017.
- Goldstein and Osher, The Split Bregman Method for L1-Regularized Problems, 2009.
- Dabov et al., Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering, 2007.
- van der Walt et al., [scikit-image: image processing in Python](https://doi.org/10.7717/peerj.453), PeerJ,
  2014.

## Acknowledgements

- The TV solver in `src/tv.rs` and `src/direct.rs` derives from the split-Bregman solver of
  [scikit-image](https://scikit-image.org) (BSD-3-Clause). `denoise_tv_bregman` keeps its Python API, and
  the tests check results against it.
- The BM3D prior is [bm3dornl](https://github.com/ornlneutronimaging/bm3dornl)'s `bm3d_core` crate (MIT).
- This code was generated with the help of agentic AI (Claude Code, by Anthropic). Its results are checked
  by the tests against scikit-image and against a NumPy reference of the MuLoG loop.

## License

despeckler is licensed under the Apache License, Version 2.0 (copyright Caltech). `LICENSE.txt` also
reproduces the notices of the third-party code it derives from or compiles in: scikit-image (BSD-3-Clause),
bm3d_core (MIT), rust-numpy (BSD-2-Clause), and the Rust crates it uses under Apache-2.0.
