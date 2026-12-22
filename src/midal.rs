//! MuLoG / MIDAL: ADMM on the log intensity with the exact Gamma likelihood and a TV prior.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::tv;

pub struct Params {
    pub looks: f32,
    pub admm_iter: usize,
    pub newton_iter: usize,
    pub warm_start: bool,
}

#[derive(Default)]
pub struct Scratch {
    pub(crate) x: Vec<f32>,
    pub(crate) dual: Vec<f32>,
    pub(crate) prior_input: Vec<f32>,
}

pub fn reserve(s: &mut Scratch, pixels: usize) {
    [&mut s.x, &mut s.dual, &mut s.prior_input]
        .into_iter()
        .for_each(|v| v.reserve_exact(pixels));
}

pub fn trigamma(x: f64) -> f64 {
    let steps = (6.0 - x).ceil().max(0.0) as usize;
    let head: f64 = (0..steps).map(|k| (x + k as f64).powi(-2)).sum();
    let inv = 1.0 / (x + steps as f64);
    let inv2 = inv * inv;
    head + inv * (1.0 + inv * (0.5 + inv * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 / 30.0)))))
}

pub fn beta(looks: f32) -> f32 {
    let looks = f64::from(looks);
    ((1.0 + 2.0 / looks) / trigamma(looks)) as f32
}

pub fn start(intensity: &[f32], s: &mut Scratch) {
    s.x.clear();
    s.x.extend(intensity.iter().map(|y| y.ln()));
    s.dual.clear();
    s.dual.resize(intensity.len(), 0.0);
    s.prior_input.clone_from(&s.x);
}

pub fn likelihood_step<'a>(
    denoised: impl Iterator<Item = &'a [f32]>,
    intensity: &[f32],
    cols: usize,
    looks: f32,
    newton_iter: usize,
    beta: f32,
    s: &mut Scratch,
) {
    let rows = denoised
        .zip(intensity.chunks_exact(cols))
        .zip(s.x.chunks_exact_mut(cols))
        .zip(s.dual.chunks_exact_mut(cols))
        .zip(s.prior_input.chunks_exact_mut(cols));
    for ((((z, y), x), dual), prior_input) in rows {
        for c in 0..cols {
            let target = z[c] - dual[c];
            let mut estimate = x[c];
            for _ in 0..newton_iter {
                let pull = looks * y[c] * (-estimate).exp();
                estimate -= (looks - pull + beta * (estimate - target)) / (pull + beta);
            }
            x[c] = estimate;
            dual[c] += estimate - z[c];
            prior_input[c] = estimate + dual[c];
        }
    }
}

pub fn solve(
    intensity: &[f32],
    prior: &tv::Params,
    m: &Params,
    state: &mut tv::State,
    s: &mut Scratch,
    cancel: &AtomicBool,
    out: &mut Vec<f32>,
) {
    let beta = beta(m.looks);
    let prior = tv::Params {
        weight: beta * prior.weight,
        ..*prior
    };
    start(intensity, s);
    for iteration in 0..m.admm_iter {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if iteration == 0 || !m.warm_start {
            tv::load(&s.prior_input, state);
        } else {
            tv::pad(&s.prior_input, state);
        }
        tv::solve(&s.prior_input, &prior, state, cancel);
        likelihood_step(tv::rows(state), intensity, state.cols, m.looks, m.newton_iter, beta, s);
    }
    out.clear();
    out.extend(tv::rows(state).flatten().map(|z| z.exp()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigamma_matches_known_values() {
        let pi2_6 = std::f64::consts::PI.powi(2) / 6.0;
        let known = [
            (1.0, pi2_6),
            (2.0, pi2_6 - 1.0),
            (0.5, std::f64::consts::PI.powi(2) / 2.0),
            (7.0, pi2_6 - (1..7).map(|k| f64::from(k).powi(-2)).sum::<f64>()),
            (20.0, pi2_6 - (1..20).map(|k| f64::from(k).powi(-2)).sum::<f64>()),
        ];
        for (x, expected) in known {
            assert!((trigamma(x) - expected).abs() < 1e-9, "trigamma({x})");
        }
    }
}
