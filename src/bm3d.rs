//! MuLoG with a BM3D prior: the ADMM loop of `midal`, with the BM3D Gaussian denoiser of bm3dornl
//! (the `bm3d_core` crate, MIT) in place of the TV solve.

use std::sync::atomic::{AtomicBool, Ordering};

use bm3d_core::orchestration::bm3d_ring_artifact_removal_with_plans;
use bm3d_core::{Bm3dConfig, Bm3dPlans, RingRemovalMode};
use ndarray::ArrayView2;

use crate::midal;

pub struct Params {
    pub looks: f32,
    pub sigma_scale: f32,
    pub admm_iter: usize,
    pub newton_iter: usize,
    pub patch_size: usize,
    pub step_size: usize,
    pub search_window: usize,
    pub max_matches: usize,
}

fn denoise(
    image: &[f32],
    rows: usize,
    cols: usize,
    sigma: f32,
    p: &Params,
    plans: &Bm3dPlans<f32>,
) -> Result<Vec<f32>, String> {
    let low = image.iter().copied().fold(f32::INFINITY, f32::min);
    let high = image.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if high <= low {
        return Ok(image.to_vec());
    }
    let config = Bm3dConfig {
        sigma_random: sigma / (high - low),
        patch_size: p.patch_size,
        step_size: p.step_size,
        search_window: p.search_window,
        max_matches: p.max_matches,
        ..Bm3dConfig::default()
    };
    let view = ArrayView2::from_shape((rows, cols), image).map_err(|error| error.to_string())?;
    let denoised = bm3d_ring_artifact_removal_with_plans(view, RingRemovalMode::Generic, &config, plans)?;
    Ok(denoised.into_raw_vec_and_offset().0)
}

pub fn solve(
    intensity: &[f32],
    rows: usize,
    cols: usize,
    p: &Params,
    s: &mut midal::Scratch,
    cancel: &AtomicBool,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    let beta = midal::beta(p.looks);
    let sigma = p.sigma_scale / beta.sqrt();
    let plans = Bm3dPlans::new(p.patch_size, p.max_matches);
    midal::start(intensity, s);
    let mut denoised = Vec::new();
    for _ in 0..p.admm_iter {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        denoised = denoise(&s.prior_input, rows, cols, sigma, p, &plans)?;
        midal::likelihood_step(
            denoised.chunks_exact(cols),
            intensity,
            cols,
            p.looks,
            p.newton_iter,
            beta,
            s,
        );
    }
    out.clear();
    out.extend(denoised.iter().map(|z| z.exp()));
    out.resize(intensity.len(), f32::NAN);
    Ok(())
}
