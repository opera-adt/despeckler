pub mod blocks;
pub mod bm3d;
pub mod direct;
pub mod fill;
pub mod midal;
pub mod tv;

#[cfg(feature = "python")]
#[pyo3::pymodule]
mod _core {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;

    use crate::{blocks, bm3d, midal, tv};

    fn run_interruptible<T: Send>(
        py: Python<'_>,
        n_threads: Option<usize>,
        work: impl FnOnce(&AtomicBool) -> T + Send,
    ) -> PyResult<T> {
        let pool = n_threads
            .map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build())
            .transpose()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let cancel = AtomicBool::new(false);
        let (pool, cancel) = (&pool, &cancel);
        py.detach(|| {
            std::thread::scope(|scope| {
                let (sender, receiver) = mpsc::channel();
                let worker = scope.spawn(move || {
                    let result = match pool {
                        Some(pool) => pool.install(|| work(cancel)),
                        None => work(cancel),
                    };
                    let _ = sender.send(result);
                });
                let mut interrupt = None;
                let result = loop {
                    match receiver.recv_timeout(Duration::from_millis(100)) {
                        Ok(result) => break Some(result),
                        Err(RecvTimeoutError::Disconnected) => break None,
                        Err(RecvTimeoutError::Timeout) if interrupt.is_none() => {
                            if let Err(error) = Python::attach(|py| py.check_signals()) {
                                cancel.store(true, Ordering::Relaxed);
                                interrupt = Some(error);
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                };
                if let Err(panic) = worker.join() {
                    std::panic::resume_unwind(panic);
                }
                match (interrupt, result) {
                    (Some(error), _) => Err(error),
                    (None, Some(result)) => Ok(result),
                    (None, None) => Err(PyRuntimeError::new_err("the solver ended without a result")),
                }
            })
        })
    }

    fn run_job<'py>(
        py: Python<'py>,
        image: PyReadonlyArray2<'py, f32>,
        job: &blocks::Job,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (rows, cols) = image.as_array().dim();
        let pixels = image.as_slice()?;
        let denoised = run_interruptible(py, n_threads, |cancel| blocks::run(pixels, rows, cols, job, cancel))?
            .map_err(PyValueError::new_err)?;
        Ok(denoised.into_pyarray(py))
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn despeckle<'py>(
        py: Python<'py>,
        image: PyReadonlyArray2<'py, f32>,
        method: &str,
        weight: f32,
        max_num_iter: usize,
        eps: f64,
        isotropic: bool,
        looks: f32,
        admm_iter: usize,
        newton_iter: usize,
        warm_start: bool,
        clip: (f32, f32),
        block_size: usize,
        halo: usize,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let method = match method {
            "tv" => blocks::Method::Tv,
            "homomorphic" => blocks::Method::Homomorphic,
            "admm" => blocks::Method::Midal(midal::Params {
                looks,
                admm_iter,
                newton_iter,
                warm_start,
            }),
            "direct" => blocks::Method::Direct(looks),
            other => return Err(PyValueError::new_err(format!("unknown method '{other}'"))),
        };
        let job = blocks::Job {
            tv: tv::Params {
                weight,
                max_num_iter,
                eps,
                isotropic,
            },
            method,
            clip,
            block: block_size,
            halo,
            grid: (1, 1),
        };
        run_job(py, image, &job, n_threads)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn despeckle_bm3d<'py>(
        py: Python<'py>,
        image: PyReadonlyArray2<'py, f32>,
        looks: f32,
        sigma_scale: f32,
        admm_iter: usize,
        newton_iter: usize,
        patch_size: usize,
        step_size: usize,
        search_window: usize,
        max_matches: usize,
        clip: (f32, f32),
        block_size: usize,
        halo: usize,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let job = blocks::Job {
            tv: tv::Params {
                weight: 1.0,
                max_num_iter: 0,
                eps: 0.0,
                isotropic: true,
            },
            method: blocks::Method::Bm3d(bm3d::Params {
                looks,
                sigma_scale,
                admm_iter,
                newton_iter,
                patch_size,
                step_size,
                search_window,
                max_matches,
            }),
            clip,
            block: block_size,
            halo,
            grid: (step_size, patch_size),
        };
        run_job(py, image, &job, n_threads)
    }
}
