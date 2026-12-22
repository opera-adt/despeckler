//! Blocked solving: each core is solved inside a haloed window and only the core is kept.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{Array2, ArrayViewMut2, Axis};
use rayon::prelude::*;

use crate::{bm3d, direct, fill, midal, tv};

pub enum Method {
    Tv,
    Homomorphic,
    Midal(midal::Params),
    Direct(f32),
    Bm3d(bm3d::Params),
}

pub struct Job {
    pub tv: tv::Params,
    pub method: Method,
    pub clip: (f32, f32),
    pub block: usize,
    pub halo: usize,
    pub grid: (usize, usize),
}

#[derive(Default)]
struct Scratch {
    window: Vec<f32>,
    valid: Vec<bool>,
    solved: Vec<f32>,
    tv: tv::State,
    midal: midal::Scratch,
    direct: direct::Scratch,
    fill: fill::Scratch,
}

fn scratch_for(job: &Job, rows: usize, cols: usize) -> Scratch {
    let (step, patch) = job.grid;
    let side = job.block.saturating_add(job.halo.saturating_mul(2));
    let (window_rows, window_cols) = (side.min(rows) + 2 * step + patch, side.min(cols) + 2 * step + patch);
    let pixels = window_rows * window_cols;
    let mut s = Scratch::default();
    s.window.reserve_exact(pixels);
    s.valid.reserve_exact(pixels);
    s.solved.reserve_exact(pixels);
    match job.method {
        Method::Midal(_) => midal::reserve(&mut s.midal, pixels),
        Method::Direct(_) => direct::reserve(&mut s.direct, pixels, window_cols),
        Method::Bm3d(_) => {
            return {
                midal::reserve(&mut s.midal, pixels);
                s
            };
        }
        Method::Tv | Method::Homomorphic => {}
    }
    tv::reserve(&mut s.tv, window_rows, window_cols);
    s
}

fn mirror(index: usize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * len - 2;
    let folded = index % period;
    if folded < len { folded } else { period - folded }
}

fn extent(start: usize, end: usize, (step, patch): (usize, usize)) -> usize {
    let length = (end - start).max(patch);
    length + (step - (length - patch) % step) % step
}

fn chunks<'a>(view: ArrayViewMut2<'a, f32>, axis: Axis, size: usize) -> Vec<ArrayViewMut2<'a, f32>> {
    let mut pieces = Vec::new();
    let mut rest = view;
    while rest.len_of(axis) > size {
        let (head, tail) = rest.split_at(axis, size);
        pieces.push(head);
        rest = tail;
    }
    pieces.push(rest);
    pieces
}

fn solve_window(rows: usize, cols: usize, job: &Job, s: &mut Scratch, cancel: &AtomicBool) -> Result<(), String> {
    if let Method::Bm3d(bm3d) = &job.method {
        return bm3d::solve(&s.window, rows, cols, bm3d, &mut s.midal, cancel, &mut s.solved);
    }
    tv::resize(&mut s.tv, rows, cols);
    s.solved.clear();
    match &job.method {
        Method::Tv => {
            tv::load(&s.window, &mut s.tv);
            tv::solve(&s.window, &job.tv, &mut s.tv, cancel);
            s.solved.extend(tv::rows(&s.tv).flatten());
        }
        Method::Homomorphic => {
            s.window.iter_mut().for_each(|v| *v = 10.0 * v.log10());
            tv::load(&s.window, &mut s.tv);
            tv::solve(&s.window, &job.tv, &mut s.tv, cancel);
            s.solved
                .extend(tv::rows(&s.tv).flatten().map(|db| 10f32.powf(db / 10.0)));
        }
        Method::Midal(midal) => midal::solve(
            &s.window,
            &job.tv,
            midal,
            &mut s.tv,
            &mut s.midal,
            cancel,
            &mut s.solved,
        ),
        Method::Direct(looks) => direct::solve(
            &s.window,
            &job.tv,
            *looks,
            &mut s.tv,
            &mut s.direct,
            cancel,
            &mut s.solved,
        ),
        Method::Bm3d(_) => {}
    }
    Ok(())
}

fn solve_block(
    image: &[f32],
    (rows, cols): (usize, usize),
    (row, col): (usize, usize),
    mut core: ArrayViewMut2<f32>,
    job: &Job,
    s: &mut Scratch,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let (core_rows, core_cols) = core.dim();
    let step = job.grid.0;
    let (top, left) = (
        row.saturating_sub(job.halo) / step * step,
        col.saturating_sub(job.halo) / step * step,
    );
    let window_rows = extent(top, (row + core_rows + job.halo).min(rows), job.grid);
    let window_cols = extent(left, (col + core_cols + job.halo).min(cols), job.grid);
    let inside = window_cols.min(cols - left);
    let (low, high) = job.clip;
    s.window.clear();
    s.valid.clear();
    for r in (top..top + window_rows).map(|r| mirror(r, rows)) {
        let source = &image[r * cols..][..cols];
        let pixels = source[left..left + inside]
            .iter()
            .chain((left + inside..left + window_cols).map(|c| &source[mirror(c, cols)]));
        s.valid.extend(pixels.clone().map(|v| v.is_finite()));
        s.window.extend(pixels.map(|v| v.clamp(low, high)));
    }
    let core_start = |i: usize| (row - top + i) * window_cols + (col - left);
    let core_has_data = (0..core_rows).any(|i| s.valid[core_start(i)..][..core_cols].contains(&true));
    if !core_has_data || cancel.load(Ordering::Relaxed) {
        core.fill(f32::NAN);
        return Ok(());
    }
    if s.valid.contains(&false) {
        fill::nearest(&mut s.window, &s.valid, window_rows, window_cols, &mut s.fill);
    }
    solve_window(window_rows, window_cols, job, s, cancel)?;
    for (i, mut out) in core.rows_mut().into_iter().enumerate() {
        let solved = &s.solved[core_start(i)..][..core_cols];
        let valid = &s.valid[core_start(i)..][..core_cols];
        out.iter_mut()
            .zip(solved)
            .zip(valid)
            .for_each(|((out, value), &valid)| *out = if valid { value.clamp(low, high) } else { f32::NAN });
    }
    Ok(())
}

pub fn run(image: &[f32], rows: usize, cols: usize, job: &Job, cancel: &AtomicBool) -> Result<Array2<f32>, String> {
    let mut out = Array2::<f32>::zeros((rows, cols));
    if rows == 0 || cols == 0 {
        return Ok(out);
    }
    let block = job.block.max(1);
    let cores: Vec<_> = chunks(out.view_mut(), Axis(0), block)
        .into_iter()
        .enumerate()
        .flat_map(|(i, band)| {
            chunks(band, Axis(1), block)
                .into_iter()
                .enumerate()
                .map(move |(j, core)| ((i * block, j * block), core))
        })
        .collect();
    if let Method::Bm3d(_) = job.method {
        let mut scratch = scratch_for(job, rows, cols);
        cores
            .into_iter()
            .try_for_each(|(origin, core)| solve_block(image, (rows, cols), origin, core, job, &mut scratch, cancel))?;
        return Ok(out);
    }
    let scratches: Vec<Mutex<Scratch>> = (0..rayon::current_num_threads())
        .map(|_| Mutex::new(scratch_for(job, rows, cols)))
        .collect();
    cores.into_par_iter().try_for_each(|(origin, core)| {
        let worker = rayon::current_thread_index().unwrap_or(0) % scratches.len();
        let mut scratch = scratches[worker].lock().expect("a block solve panicked");
        solve_block(image, (rows, cols), origin, core, job, &mut scratch, cancel)
    })?;
    Ok(out)
}
