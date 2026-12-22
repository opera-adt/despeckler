//! Single-loop MIDAL: the Newton step on the Gamma likelihood is folded into the split-Bregman sweep,
//! so there is no outer ADMM loop. The border is reflected from the current estimate every sweep.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{midal, tv};

#[derive(Default)]
pub struct Scratch {
    log_intensity: Vec<f32>,
    gain: Vec<f32>,
}

pub fn reserve(s: &mut Scratch, pixels: usize, cols: usize) {
    s.log_intensity.reserve_exact(pixels);
    s.gain.reserve_exact(cols);
}

fn sweep(
    intensity: &[f32],
    looks: f32,
    coupling: f32,
    shrink: impl Fn(f32, f32) -> (f32, f32),
    s: &mut tv::State,
    gain: &mut [f32],
) -> f64 {
    let (rows, n, width) = (s.rows, s.cols, s.cols + 2);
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
        let y = &intensity[(r - 1) * n..][..n];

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
            let pull = looks * y[c] * (-center[c]).exp();
            let curvature = pull + 4.0 * coupling;
            let stencil = pre[c] + dx_left[c] - bx_left[c];
            gain[c] = coupling / curvature;
            pre[c] = (pull * (center[c] + 1.0) - looks + coupling * stencil) / curvature;
        }

        let mut left = u_row[0];
        for ((value, &start), &gain) in u_row[1..][..n].iter_mut().zip(pre.iter()).zip(gain.iter()) {
            let updated = start + gain * left;
            let change = updated - *value;
            squared_change += f64::from(change * change);
            *value = updated;
            left = updated;
        }
    }
    squared_change
}

pub fn solve(
    intensity: &[f32],
    prior: &tv::Params,
    looks: f32,
    state: &mut tv::State,
    s: &mut Scratch,
    cancel: &AtomicBool,
    out: &mut Vec<f32>,
) {
    let coupling = 2.0 * midal::beta(looks);
    let lam = coupling * prior.weight;
    let threshold = 1.0 / lam;
    s.log_intensity.clear();
    s.log_intensity.extend(intensity.iter().map(|y| y.ln()));
    s.gain.clear();
    s.gain.resize(state.cols, 0.0);
    tv::load(&s.log_intensity, state);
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
    let pixels = intensity.len() as f64;
    let mut rmse = f64::MAX;
    let mut iterations = 0;
    while iterations < prior.max_num_iter && rmse > prior.eps && !cancel.load(Ordering::Relaxed) {
        tv::pad_from_estimate(state);
        let squared_change = if prior.isotropic {
            sweep(intensity, looks, coupling, isotropic, state, &mut s.gain)
        } else {
            sweep(intensity, looks, coupling, anisotropic, state, &mut s.gain)
        };
        rmse = (squared_change / pixels).sqrt();
        iterations += 1;
    }
    out.extend(tv::rows(state).flatten().map(|x| x.exp()));
}
