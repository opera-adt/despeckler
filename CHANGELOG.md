# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [PEP 440](https://www.python.org/dev/peps/pep-0440/)
and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.1]

### Added
* `denoise_tv_bregman`: split-Bregman total-variation denoising with the arguments and results of `skimage.restoration.denoise_tv_bregman`, written in Rust. The sweep is reordered so that only a one-multiply-add recurrence per row is serial.
* `despeckle_homomorphic`: SAR intensity despeckling by TV in dB (clip, `10 log10`, TV, `10 ** (x / 10)`, clip).
* `despeckle_midal`: SAR intensity despeckling with the Gamma likelihood and a TV prior (MIDAL / MuLoG). Two solvers for the same objective: `'direct'` (default), which folds the Newton step on the likelihood into the TV sweep, and `'admm'`, which with `warm_start=False, admm_iter=6, newton_iter=3` is the MuLoG loop with a scikit-image TV prior.
* `despeckle_bm3d`: MuLoG with a BM3D prior. BM3D is the `bm3d_core` crate of [bm3dornl](https://github.com/ornlneutronimaging/bm3dornl) in its white-noise mode, compiled into the extension, so numpy stays the only runtime dependency. One pass matches the `bm3dornl` Python package exactly.
* Blocked solving for all routines (`block_size`, `halo`, `n_threads`): each block is solved inside a halo that is discarded, blocks run on a thread pool with the GIL released, and memory is the input, the output and a fixed scratch area per thread.
* Nodata handling: non-finite pixels are filled from the nearest valid pixel inside each block for the solve and returned as NaN; blocks without data are skipped.
* Type information: the package is marked typed (`py.typed`) and ships a stub of the Rust extension (`_core.pyi`), so type checkers check calls into despeckler.
* `estimate_looks` and `flat_window_enl`: the equivalent number of looks as the median of mean² / variance over the flattest windows, chosen with a first despeckling pass. Moved from the notebooks.
* `despeckler.rio_tools`, with the `io` extra (rasterio, click): `despeckle_file` despeckles one band of a raster file into a COG. A band larger than `max_pixels` is read in strips of whole rows that start on the block grid and carry whole blocks of context, so the result is the in-memory result bit for bit. Looks are measured when not given, and every argument is recorded in the tags. `write_cog` writes float32 COGs with ZSTD behind the floating-point predictor and values rounded to 16 mantissa bits (at most 3.3e-5 dB), about a quarter smaller than lossless. `read_band` reads a band with its nodata value and mask as NaN.
* Command line, with the `io` extra: `despeckler run_tv`, `run_homomorphic`, `run_midal` and `run_bm3d` despeckle one band of a raster file into a COG through `despeckle_file`, with every argument of the routine as an option of the same name and default.
* Notebooks: a basic demo on an OPERA RTC-S1 burst, a full comparison on that burst and on a subset of a NISAR GCOV frame, a benchmark, and applying the routines in tiles to a larger area.
* Tests against scikit-image and a NumPy reference of the MuLoG loop, and GitHub Actions for tests, linting (ruff, rustfmt, clippy), type checking with ty and wheels on PyPI built from each GitHub release.
