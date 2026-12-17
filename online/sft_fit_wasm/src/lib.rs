//! The SFT calibration fit for the browser (Visual_AudioWM DECISIONS 41).
//!
//! What the lab does on the spot after the calibration trials (`adaptive_vawm_EN.py`, `fit_points`): fit the
//! log-normal race model with an ogival link, an estimated ceiling L and a same/different criterion b0
//! (`adaptivesft/models_v2.py`, `build_model(link="ogival", L="estimate", bias=True)`) with NUTS, then read the two
//! psychometric points off the posterior (`adaptivesft/salience.py`, `find_points`): the 50 % point and the plateau.
//! PyMC cannot run in a browser. This crate is the same model written out by hand (log density and gradient) and the
//! same sampler library (nuts-rs, which nutpie wraps), compiled to WebAssembly.
//!
//! The model, per trial (rt in s, correct 0/1, x = intensity in model units):
//!
//! ```text
//!     d(x)   = b0 + ½·L·logistic(slope·(x − midpoint))
//!     z_win  = mu − d·(2c − 1)        z_lose = mu + d·(2c − 1)        t = rt − psi
//!     ln L   = ln f(t; z_win, σ) + ln S(t; z_lose, σ)                 f, S: log-normal density and survival
//! ```
//!
//! σ is the parameter PyMC calls `varZ` (used as the SD, as in lnrm2.stan). Priors, as in `build_model`:
//!
//! ```text
//!     mu ~ N(0, 1)    varZ ~ InvGamma(1, 0.1)    psi ~ U(0, min rt)    slope ~ HalfNormal(2)
//!     midpoint ~ N(0, 2)    L ~ HalfNormal(10)    b0 ~ N(0, 2)
//! ```
//!
//! The sampler works on unconstrained values, with PyMC's default transforms and their Jacobians:
//! `theta = [mu, ln varZ, logit(psi / min rt), ln slope, midpoint, ln L, b0]`.
//!
//! One difference from PyMC that is on purpose: PyMC computes ln S as log1mexp(logcdf), which becomes −inf once the
//! losing accumulator's survival is below about 1e-16; here ln S stays finite out there (asymptotic series). Those
//! points carry no posterior mass either way.

use nuts_rs::{Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, LogpError, Settings};
use nuts_storable::HasDims;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;
use std::fmt;

pub const DIM: usize = 7;
const LN_2PI: f64 = 1.837_877_066_409_345_3;
const SQRT_2: f64 = std::f64::consts::SQRT_2;
/// Above this standardised value ln S and the hazard come from the asymptotic series (erfc is still exact to
/// rounding there, but phi / Q divides two tiny numbers).
const TAIL: f64 = 25.0;

// ---- the model ----

pub struct Model {
    pub x: Vec<f64>,
    pub rt: Vec<f64>,
    pub k: Vec<f64>, // 2·correct − 1
    pub min_rt: f64,
}

#[derive(Debug)]
pub struct NotFinite;
impl fmt::Display for NotFinite {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "the log density is not finite at this point")
    }
}
impl std::error::Error for NotFinite {}
impl LogpError for NotFinite {
    fn is_recoverable(&self) -> bool {
        true // the sampler treats the step as a divergence and goes on
    }
}

/// ln Q(w) and the hazard h(w) = phi(w) / Q(w), Q = upper tail of the standard normal.
fn ln_q_and_hazard(w: f64) -> (f64, f64) {
    if w < TAIL {
        let q = 0.5 * libm::erfc(w / SQRT_2);
        let phi = libm::exp(-0.5 * w * w - 0.5 * LN_2PI);
        (libm::log(q), phi / q)
    } else {
        // Q(w) = phi(w)/w · (1 − 1/w² + 3/w⁴ − 15/w⁶ + …)
        let w2 = w * w;
        let s = 1.0 - 1.0 / w2 + 3.0 / (w2 * w2) - 15.0 / (w2 * w2 * w2);
        (-0.5 * w2 - 0.5 * LN_2PI - libm::log(w) + libm::log(s), w / s)
    }
}

fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 { 1.0 / (1.0 + libm::exp(-u)) } else { let e = libm::exp(u); e / (1.0 + e) }
}

impl Model {
    pub fn new(x: &[f64], rt: &[f64], correct: &[f64]) -> Self {
        let min_rt = rt.iter().cloned().fold(f64::INFINITY, f64::min);
        Model { x: x.to_vec(), rt: rt.to_vec(), k: correct.iter().map(|c| 2.0 * c - 1.0).collect(), min_rt }
    }

    /// The constrained parameters [mu, varZ, psi, slope, midpoint, L, b0] of an unconstrained point.
    pub fn constrain(&self, th: &[f64]) -> [f64; DIM] {
        [th[0], libm::exp(th[1]), self.min_rt * sigmoid(th[2]), libm::exp(th[3]), th[4], libm::exp(th[5]), th[6]]
    }

    /// The lab's starting values (`build_model`, initvals) on the unconstrained scale.
    pub fn init(&self) -> [f64; DIM] {
        let mean_x = self.x.iter().sum::<f64>() / self.x.len() as f64;
        [1.0, libm::log(0.5), libm::log(0.3 / 0.7), 0.0, mean_x, libm::log(10.0), -0.5]
    }

    /// Log posterior density of the unconstrained point (constants included, as PyMC's model logp) and its gradient.
    pub fn logp_grad(&self, th: &[f64], g: &mut [f64]) -> f64 {
        let [mu, s, psi, slope, mid, big_l, b0] = self.constrain(th);
        let sg = sigmoid(th[2]);
        let mut lp = 0.0;
        // priors + log Jacobians of the transforms
        lp += -0.5 * LN_2PI - 0.5 * mu * mu; // mu ~ N(0, 1)
        g[0] = -mu;
        lp += libm::log(0.1) - 2.0 * th[1] - 0.1 / s + th[1]; // varZ ~ InvGamma(1, 0.1); + ln varZ
        g[1] = -1.0 + 0.1 / s;
        lp += libm::log(sg) + libm::log(1.0 - sg); // psi ~ U(0, m): −ln m + ln m + ln sg + ln(1 − sg)
        g[2] = 1.0 - 2.0 * sg;
        let half_normal = |v: f64, sd: f64| 0.5 * libm::log(2.0 / std::f64::consts::PI) - libm::log(sd) - 0.5 * v * v / (sd * sd);
        lp += half_normal(slope, 2.0) + th[3]; // slope ~ HalfNormal(2); + ln slope
        g[3] = -slope * slope / 4.0 + 1.0;
        lp += -0.5 * LN_2PI - libm::log(2.0) - 0.5 * mid * mid / 4.0; // midpoint ~ N(0, 2)
        g[4] = -mid / 4.0;
        lp += half_normal(big_l, 10.0) + th[5]; // L ~ HalfNormal(10); + ln L
        g[5] = -big_l * big_l / 100.0 + 1.0;
        lp += -0.5 * LN_2PI - libm::log(2.0) - 0.5 * b0 * b0 / 4.0; // b0 ~ N(0, 2)
        g[6] = -b0 / 4.0;

        // likelihood; derivatives first with respect to the constrained values
        let (mut d_mu, mut d_s, mut d_psi, mut d_slope, mut d_mid, mut d_l, mut d_b0) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..self.x.len() {
            let (x, k) = (self.x[i], self.k[i]);
            let t = self.rt[i] - psi;
            let lt = libm::log(t);
            let gl = sigmoid(slope * (x - mid));
            let d = b0 + 0.5 * big_l * gl;
            let a = (lt - (mu - d * k)) / s; // winner, standardised
            let w = (lt - (mu + d * k)) / s; // loser, standardised
            let (ln_q, h) = ln_q_and_hazard(w);
            lp += -lt - libm::log(s) - 0.5 * LN_2PI - 0.5 * a * a + ln_q;
            let d_d = k * (h - a) / s;
            d_mu += (a + h) / s;
            d_s += (-1.0 + a * a + h * w) / s;
            d_psi += (1.0 + (a + h) / s) / t;
            d_b0 += d_d;
            d_l += d_d * 0.5 * gl;
            d_slope += d_d * 0.5 * big_l * gl * (1.0 - gl) * (x - mid);
            d_mid -= d_d * 0.5 * big_l * gl * (1.0 - gl) * slope;
        }
        g[0] += d_mu;
        g[1] += d_s * s;
        g[2] += d_psi * self.min_rt * sg * (1.0 - sg);
        g[3] += d_slope * slope;
        g[4] += d_mid;
        g[5] += d_l * big_l;
        g[6] += d_b0;
        lp
    }
}

impl HasDims for &Model {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".to_string(), DIM as u64)])
    }
}

impl CpuLogpFunc for &Model {
    type LogpError = NotFinite;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        DIM
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, NotFinite> {
        let lp = self.logp_grad(position, gradient);
        if lp.is_finite() && gradient.iter().all(|v| v.is_finite()) { Ok(lp) } else { Err(NotFinite) }
    }

    fn expand_vector<R: rand::Rng + ?Sized>(&mut self, _rng: &mut R, array: &[f64]) -> Result<Vec<f64>, CpuMathError> {
        Ok(array.to_vec())
    }
}

// ---- sampling ----

pub struct FitSettings {
    pub tune: u64,
    pub draws: u64,
    pub chains: u64,
    pub target_accept: f64,
    pub seed: u64,
}

pub struct Fit {
    /// constrained draws, one row of DIM values per draw, chain after chain
    pub draws: Vec<f64>,
    pub chains: usize,
    pub draws_per_chain: usize,
    pub divergences: u64,
    pub gradient_evals: u64,
}

/// `chains` chains one after the other (a browser tab has one thread here), each started at the lab's starting values
/// moved by a uniform(−1, 1) jitter on the unconstrained scale.
pub fn sample(model: &Model, cfg: &FitSettings) -> Result<Fit, String> {
    let mut settings = DiagNutsSettings { num_tune: cfg.tune, num_draws: cfg.draws, num_chains: cfg.chains as usize, seed: cfg.seed, ..Default::default() };
    settings.adapt_options.step_size_settings.target_accept = cfg.target_accept;
    let mut out = Fit { draws: Vec::with_capacity((cfg.chains * cfg.draws) as usize * DIM), chains: cfg.chains as usize,
                        draws_per_chain: cfg.draws as usize, divergences: 0, gradient_evals: 0 };
    for c in 0..cfg.chains {
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed.wrapping_add(1_000_003 * (c + 1)));
        let mut start = model.init();
        let mut scratch = [0.0; DIM];
        let mut tries = 0;
        loop {
            let mut p = start;
            for v in p.iter_mut() {
                *v += rng.random_range(-1.0..1.0);
            }
            let lp = model.logp_grad(&p, &mut scratch);
            if lp.is_finite() && scratch.iter().all(|v| v.is_finite()) {
                start = p;
                break;
            }
            tries += 1;
            if tries > 100 {
                return Err("no starting point with a finite log density".to_string());
            }
        }
        let mut chain = settings.new_chain(c, CpuMath::new(model), &mut rng).map_err(|e| format!("{e:#}"))?;
        chain.set_position(&start).map_err(|e| format!("{e:#}"))?;
        for _ in 0..(cfg.tune + cfg.draws) {
            let (pos, progress) = chain.draw().map_err(|e| format!("{e:#}"))?;
            out.gradient_evals += progress.num_steps;
            if !progress.tuning {
                out.divergences += progress.diverging as u64;
                out.draws.extend_from_slice(&model.constrain(&pos));
            }
        }
    }
    Ok(out)
}

// ---- the two points (adaptivesft/salience.py: find_points, _pack) ----

/// numpy's default percentile (linear interpolation) of the finite values; NaN when there is none.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn finite_sorted(v: &[f64]) -> Vec<f64> {
    let mut s: Vec<f64> = v.iter().cloned().filter(|a| a.is_finite()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s
}

fn median(v: &[f64]) -> f64 {
    percentile(&finite_sorted(v), 50.0)
}

/// Split R-hat of one parameter (each chain cut in two halves; no rank normalisation): a plain convergence check.
fn split_rhat(draws: &[f64], col: usize, chains: usize, per_chain: usize) -> f64 {
    let half = per_chain / 2;
    if half < 2 {
        return f64::NAN;
    }
    let (mut means, mut vars) = (Vec::new(), Vec::new());
    for c in 0..chains {
        for part in 0..2 {
            let vals: Vec<f64> = (0..half).map(|i| draws[(c * per_chain + part * half + i) * DIM + col]).collect();
            let m = vals.iter().sum::<f64>() / half as f64;
            means.push(m);
            vars.push(vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (half as f64 - 1.0));
        }
    }
    let n = half as f64;
    let m_all = means.iter().sum::<f64>() / means.len() as f64;
    let b = n * means.iter().map(|m| (m - m_all) * (m - m_all)).sum::<f64>() / (means.len() as f64 - 1.0);
    let w = vars.iter().sum::<f64>() / vars.len() as f64;
    (((n - 1.0) / n * w + b / n) / w).sqrt()
}

pub const N_OUT: usize = 24;

/// The summary the caller gets, in MODEL units (see sft_fit.js for the layout by name).
pub fn summarise(fit: &Fit, plateau: f64, min_rt: f64) -> [f64; N_OUT] {
    let n = fit.draws.len() / DIM;
    let col = |j: usize| -> Vec<f64> { (0..n).map(|i| fit.draws[i * DIM + j]).collect() };
    let (mu, var_z, psi, slope, mid, big_l, b0) = (col(0), col(1), col(2), col(3), col(4), col(5), col(6));
    let logit = |p: f64| libm::log(p / (1.0 - p));
    let a: Vec<f64> = big_l.iter().map(|l| 0.5 * l).collect(); // A = L · ogival_offset, ogival_offset = ½
    let x50: Vec<f64> = (0..n).map(|i| {
        let frac = -b0[i] / a[i];
        if frac > 0.0 && frac < 1.0 && slope[i] > 0.0 { mid[i] + logit(frac) / slope[i] } else { f64::NAN }
    }).collect();
    let xpl: Vec<f64> = (0..n).map(|i| if slope[i] > 0.0 { mid[i] + logit(plateau) / slope[i] } else { f64::NAN }).collect();
    let pack = |v: &[f64]| -> [f64; 4] {
        let s = finite_sorted(v);
        [percentile(&s, 50.0), percentile(&s, 5.0), percentile(&s, 95.0), 1.0 - s.len() as f64 / n as f64]
    };
    let (lo, hi) = (pack(&x50), pack(&xpl));
    let frac_b0_ge0 = b0.iter().filter(|v| **v >= 0.0).count() as f64 / n as f64;
    let frac_never = (0..n).filter(|i| -b0[*i] >= a[*i]).count() as f64 / n as f64;
    let rhat = (0..DIM).map(|j| split_rhat(&fit.draws, j, fit.chains, fit.draws_per_chain)).fold(f64::NAN, f64::max);
    [0.0, n as f64, fit.divergences as f64, lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3],
     median(&b0), median(&slope), median(&mid), median(&a), median(&var_z), median(&mu), median(&psi),
     frac_b0_ge0, frac_never, rhat, min_rt, fit.gradient_evals as f64, DIM as f64]
}

// ---- the WebAssembly interface: plain C functions over the module's memory (no JS glue to generate) ----

static mut LAST_DRAWS: Vec<f64> = Vec::new();

#[unsafe(no_mangle)]
pub extern "C" fn sft_alloc(n_f64: usize) -> *mut f64 {
    let mut v = Vec::<f64>::with_capacity(n_f64);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` must come from `sft_alloc(n_f64)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sft_free(p: *mut f64, n_f64: usize) {
    unsafe { drop(Vec::from_raw_parts(p, 0, n_f64)) }
}

/// Fit and summarise. `x`, `rt`, `correct`: n values each; `out`: N_OUT values. Returns 0, or 1 when the fit failed
/// (out[0] is then 1 as well). x is in model units.
/// # Safety
/// The pointers must be valid for the lengths given.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sft_fit(x: *const f64, rt: *const f64, correct: *const f64, n: usize, tune: u32, draws: u32, chains: u32,
                                 target_accept: f64, seed: u32, plateau: f64, out: *mut f64) -> i32 {
    let (x, rt, correct) = unsafe { (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts(rt, n), std::slice::from_raw_parts(correct, n)) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, N_OUT) };
    let model = Model::new(x, rt, correct);
    let cfg = FitSettings { tune: tune as u64, draws: draws as u64, chains: chains as u64, target_accept, seed: seed as u64 };
    match sample(&model, &cfg) {
        Ok(fit) => {
            out.copy_from_slice(&summarise(&fit, plateau, model.min_rt));
            unsafe { LAST_DRAWS = fit.draws };
            0
        }
        Err(_) => {
            out.fill(f64::NAN);
            out[0] = 1.0;
            1
        }
    }
}

/// The draws of the last fit: `sft_draws_len()` values, DIM per draw [mu, varZ, psi, slope, midpoint, L, b0].
#[unsafe(no_mangle)]
pub extern "C" fn sft_draws_ptr() -> *const f64 {
    unsafe { (*std::ptr::addr_of!(LAST_DRAWS)).as_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sft_draws_len() -> usize {
    unsafe { (*std::ptr::addr_of!(LAST_DRAWS)).len() }
}

/// Log density and gradient at one unconstrained point (for checking against PyMC). `theta`, `grad`: DIM values.
/// # Safety
/// The pointers must be valid for the lengths given.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sft_logp(x: *const f64, rt: *const f64, correct: *const f64, n: usize, theta: *const f64, grad: *mut f64) -> f64 {
    let (x, rt, correct) = unsafe { (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts(rt, n), std::slice::from_raw_parts(correct, n)) };
    let (theta, grad) = unsafe { (std::slice::from_raw_parts(theta, DIM), std::slice::from_raw_parts_mut(grad, DIM)) };
    Model::new(x, rt, correct).logp_grad(theta, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Model {
        let x = [0.8, 1.4, 2.0, 2.8, 4.5, 7.0, 0.8, 1.4, 2.0, 2.8, 4.5, 7.0];
        let rt = [0.92, 1.31, 0.77, 0.66, 0.58, 0.49, 1.60, 0.88, 1.05, 0.71, 0.52, 0.55];
        let c = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        Model::new(&x, &rt, &c)
    }

    #[test]
    fn gradient_is_the_derivative_of_the_log_density() {
        let m = toy();
        for th in [[1.0, -0.7, -0.8, 0.0, 2.5, 2.3, -0.5], [0.2, 0.1, 1.5, 0.6, 1.0, 0.5, 0.3], [-0.5, -1.5, -3.0, -1.0, 4.0, 3.0, -2.0]] {
            let mut g = [0.0; DIM];
            m.logp_grad(&th, &mut g);
            for j in 0..DIM {
                let h = 1e-6;
                let (mut up, mut dn) = (th, th);
                up[j] += h;
                dn[j] -= h;
                let mut scratch = [0.0; DIM];
                let num = (m.logp_grad(&up, &mut scratch) - m.logp_grad(&dn, &mut scratch)) / (2.0 * h);
                assert!((num - g[j]).abs() < 1e-5 * (1.0 + g[j].abs()), "theta {th:?} parameter {j}: numeric {num} analytic {}", g[j]);
            }
        }
    }

    #[test]
    fn the_tail_series_joins_the_exact_value() {
        for w in [24.9, 25.0, 25.1, 30.0] {
            let exact_q = 0.5 * libm::erfc(w / SQRT_2);
            let (ln_q, h) = ln_q_and_hazard(w);
            assert!((ln_q - libm::log(exact_q)).abs() < 1e-9, "w {w}");
            let phi = libm::exp(-0.5 * w * w - 0.5 * LN_2PI);
            assert!((h - phi / exact_q).abs() < 1e-7 * h, "w {w}");
        }
    }

    #[test]
    fn a_short_fit_runs_and_finds_finite_points() {
        let m = toy();
        let fit = sample(&m, &FitSettings { tune: 300, draws: 300, chains: 2, target_accept: 0.9, seed: 1 }).unwrap();
        assert_eq!(fit.draws.len(), 2 * 300 * DIM);
        let s = summarise(&fit, 0.9, m.min_rt);
        assert!(s[7].is_finite() && s[15] > 0.0 && s[17] > 0.0 && s[17] < m.min_rt, "{s:?}");
    }
}
