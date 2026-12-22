//! Split-Bregman total variation. The arithmetic is that of scikit-image's `_denoise_tv_bregman`
//! (BSD-3-Clause), with each row split into passes so only `u[c] = pre[c] + a * u[c - 1]` is serial.

use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy)]
pub struct Params {
    pub weight: f32,
    pub max_num_iter: usize,
    pub eps: f64,
    pub isotropic: bool,
}

#[derive(Default)]
pub struct State {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) u: Vec<f32>,
    pub(crate) dx: Vec<f32>,
    pub(crate) dy: Vec<f32>,
    pub(crate) bx: Vec<f32>,
    pub(crate) by: Vec<f32>,
    pub(crate) pre: Vec<f32>,
}

pub fn reserve(s: &mut State, rows: usize, cols: usize) {
    let padded = (rows + 2) * (cols + 2);
    [&mut s.u, &mut s.dx, &mut s.dy, &mut s.bx, &mut s.by]
        .into_iter()
        .for_each(|v| v.reserve_exact(padded));
    s.pre.reserve_exact(cols);
}

pub fn resize(s: &mut State, rows: usize, cols: usize) {
    let padded = (rows + 2) * (cols + 2);
    (s.rows, s.cols) = (rows, cols);
    [&mut s.u, &mut s.dx, &mut s.dy, &mut s.bx, &mut s.by]
        .into_iter()
        .for_each(|v| v.resize(padded, 0.0));
    s.pre.resize(cols, 0.0);
}

pub fn pad(f: &[f32], s: &mut State) {
    let (rows, cols, width) = (s.rows, s.cols, s.cols + 2);
    let image_row = |r: usize| &f[r * cols..(r + 1) * cols];
    s.u.chunks_exact_mut(width)
        .skip(1)
        .zip(f.chunks_exact(cols))
        .for_each(|(padded, row)| {
            padded[0] = row[1.min(cols - 1)];
            padded[cols + 1] = row[cols - 1];
        });
    s.u[1..=cols].copy_from_slice(image_row(1.min(rows - 1)));
    s.u[(rows + 1) * width + 1..][..cols].copy_from_slice(image_row(rows - 1));
}

pub fn pad_from_estimate(s: &mut State) {
    let (rows, cols, width) = (s.rows, s.cols, s.cols + 2);
    s.u.chunks_exact_mut(width).skip(1).take(rows).for_each(|row| {
        row[0] = row[2.min(cols)];
        row[cols + 1] = row[cols];
    });
    s.u.copy_within(2.min(rows) * width + 1..2.min(rows) * width + 1 + cols, 1);
    s.u.copy_within(rows * width + 1..rows * width + 1 + cols, (rows + 1) * width + 1);
}

pub fn load(f: &[f32], s: &mut State) {
    let (cols, width) = (s.cols, s.cols + 2);
    [&mut s.dx, &mut s.dy, &mut s.bx, &mut s.by]
        .into_iter()
        .for_each(|v| v.fill(0.0));
    s.u.chunks_exact_mut(width)
        .skip(1)
        .zip(f.chunks_exact(cols))
        .for_each(|(padded, row)| padded[1..=cols].copy_from_slice(row));
    pad(f, s);
}

pub fn rows(s: &State) -> impl Iterator<Item = &[f32]> {
    s.u.chunks_exact(s.cols + 2)
        .skip(1)
        .take(s.rows)
        .map(|row| &row[1..=s.cols])
}

fn sweep(f: &[f32], weight: f32, lam: f32, shrink: impl Fn(f32, f32) -> (f32, f32), s: &mut State) -> f64 {
    let (rows, n, width) = (s.rows, s.cols, s.cols + 2);
    let scale = 1.0 / (weight + 4.0 * lam);
    let (a, data) = (lam * scale, weight * scale);
    let pre = &mut s.pre[..n];
    let mut squared_change = 0f64;
    for r in 1..=rows {
        let (u_above, u_rest) = s.u.split_at_mut(r * width);
        let (u_row, u_below) = u_rest.split_at_mut(width);
        let (dy_above, dy_rest) = s.dy.split_at_mut(r * width);
        let (by_above, by_rest) = s.by.split_at_mut(r * width);
        let up = &u_above[(r - 1) * width + 1..][..n];
        let down = &u_below[1..][..n];
        let dy_up = &dy_above[(r - 1) * width + 1..][..n];
        let by_up = &by_above[(r - 1) * width + 1..][..n];
        let dy = &mut dy_rest[1..][..n];
        let by = &mut by_rest[1..][..n];
        let dx_row = &mut s.dx[r * width..][..width];
        let bx_row = &mut s.bx[r * width..][..width];
        let f_row = &f[(r - 1) * n..][..n];

        let center = &u_row[1..][..n];
        let right = &u_row[2..][..n];
        let dx = &mut dx_row[1..][..n];
        let bx = &mut bx_row[1..][..n];
        for c in 0..n {
            let ux = right[c] - center[c];
            let uy = down[c] - center[c];
            let (dxx, dyy) = shrink(ux + bx[c], uy + by[c]);
            pre[c] = (down[c] + up[c] + right[c]) - dx[c] + (dy_up[c] - dy[c]) + bx[c] + (by[c] - by_up[c]);
            dx[c] = dxx;
            dy[c] = dyy;
            bx[c] += ux - dxx;
            by[c] += uy - dyy;
        }

        let dx_left = &dx_row[..n];
        let bx_left = &bx_row[..n];
        for c in 0..n {
            pre[c] = a * (pre[c] + dx_left[c] - bx_left[c]) + data * f_row[c];
        }

        let mut left = u_row[0];
        for (value, &start) in u_row[1..][..n].iter_mut().zip(pre.iter()) {
            let updated = start + a * left;
            let change = updated - *value;
            squared_change += f64::from(change * change);
            *value = updated;
            left = updated;
        }
    }
    squared_change
}

pub fn solve(f: &[f32], p: &Params, s: &mut State, cancel: &AtomicBool) -> usize {
    let lam = 2.0 * p.weight;
    let threshold = 1.0 / lam;
    let pixels = (s.rows * s.cols) as f64;
    let isotropic = |tx: f32, ty: f32| {
        let magnitude = (tx * tx + ty * ty).sqrt() * lam;
        let gain = magnitude / (magnitude + 1.0);
        (gain * tx, gain * ty)
    };
    let anisotropic = |tx: f32, ty: f32| {
        (
            tx - tx.clamp(-threshold, threshold),
            ty - ty.clamp(-threshold, threshold),
        )
    };
    let mut rmse = f64::MAX;
    let mut iterations = 0;
    while iterations < p.max_num_iter && rmse > p.eps && !cancel.load(Ordering::Relaxed) {
        let squared_change = if p.isotropic {
            sweep(f, p.weight, lam, isotropic, s)
        } else {
            sweep(f, p.weight, lam, anisotropic, s)
        };
        rmse = (squared_change / pixels).sqrt();
        iterations += 1;
    }
    iterations
}
