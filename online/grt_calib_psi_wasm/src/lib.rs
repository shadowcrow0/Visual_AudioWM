//! The two Psi procedures of the GRT calibration, for the browser (Visual_AudioWM DECISIONS 41).
//!
//! A port of the parts of AGRT.py (Glavan 2022, GPL-3; Psi method of Kontsevich & Tyler 1999) that the two calibration
//! blocks of GRTv3_ada_EN.py use. Until plan version 4 this was written in JavaScript (online/grt_calib/psi.js); this
//! file is that JavaScript moved to Rust statement by statement, same operands in the same order, and compiled to
//! WebAssembly. What changes: exp, log and log10 are now this module's own code (libm) instead of the browser's
//! Math.exp / Math.log / Math.log10, whose last bit is allowed to differ between browsers; inside WebAssembly every
//! browser computes the same bits. The comments on WHY each formula is what it is are in psi.js, which keeps the
//! interface and now only calls this module.
//!
//!   agrtPsiObject.__init__          AGRT.py:81-133   grids, uniform prior, the likelihood table P(r | alpha, beta, x)
//!   agrtPsiObject.update            AGRT.py:140-158  posterior, expected entropy of every candidate x, the next x
//!   agrtPsiObject.estimateLambda    AGRT.py:160-161  posterior means of alpha and beta
//!   agrtPsiObject.estimateThreshold AGRT.py:163-171  the two stimulus levels for a target accuracy
//!   AGRTHandler.__init__            AGRT.py:287-316  marginal lapse and the beta range, from the stimulus range

pub const TIE_TOL: f64 = 1e-12;
const INV_SQRT_2PI: f64 = 0.3989422804014327; // 1 / sqrt(2 pi)
const TWO_OVER_SQRT_PI: f64 = 1.1283791670955126; // 2 / sqrt(pi)
const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Phi(a) - 1/2 for 0 <= a < 5.5, by the series (all terms positive, summed until they stop mattering).
fn centre(a: f64) -> f64 {
    let a2 = a * a;
    let (mut term, mut sum) = (a, a);
    let mut n = 3.0;
    while n < 2000.0 {
        term *= a2 / n;
        let s = sum + term;
        if s == sum {
            break;
        }
        sum = s;
        n += 2.0;
    }
    INV_SQRT_2PI * libm::exp(-0.5 * a2) * sum
}

/// P(Z > a) for a >= 5.5, by the continued fraction.
fn tail(a: f64) -> f64 {
    let mut f = a;
    let mut k = 60.0;
    while k >= 1.0 {
        f = a + k / f;
        k -= 1.0;
    }
    INV_SQRT_2PI * libm::exp(-0.5 * a * a) / f
}

pub fn norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let a = z.abs();
    let upper = if a < 5.5 { 0.5 - centre(a) } else { tail(a) };
    if z > 0.0 { 1.0 - upper } else { upper }
}

pub fn erf(x: f64) -> f64 {
    let a = x.abs() * SQRT2;
    let v = if a < 5.5 { 2.0 * centre(a) } else { 1.0 - 2.0 * tail(a) };
    if x < 0.0 { -v } else { v }
}

/// Winitzki's closed form as a start, then Newton steps on erf.
pub fn erfinv(y: f64) -> f64 {
    if !(y > -1.0 && y < 1.0) {
        return if y == 1.0 { f64::INFINITY } else if y == -1.0 { f64::NEG_INFINITY } else { f64::NAN };
    }
    if y == 0.0 {
        return 0.0;
    }
    let a = 0.147;
    let ln = libm::log(1.0 - y * y);
    let t = 2.0 / (std::f64::consts::PI * a) + ln / 2.0;
    let sign = if y > 0.0 { 1.0 } else { -1.0 };
    let mut x = sign * libm::sqrt(libm::sqrt(t * t - ln / a) - t);
    for _ in 0..6 {
        let dx = (erf(x) - y) / (TWO_OVER_SQRT_PI * libm::exp(-x * x));
        x -= dx;
        if dx.abs() <= 1e-16 * x.abs() {
            break;
        }
    }
    x
}

/// np.linspace(start, stop, num, endpoint=True): y = arange(num) * step + start, then y[-1] = stop.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / (num as f64 - 1.0);
    let mut out: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    out[num - 1] = stop;
    out
}

pub fn marginal_lapse(lapse: f64) -> f64 {
    1.0 - libm::sqrt(1.0 - lapse)
}

/// AGRTHandler.__init__, AGRT.py:288 and :295-303, for one dimension: [lowest, highest] beta.
pub fn beta_range(lo: f64, hi: f64, steps: f64, lapse: f64) -> [f64; 2] {
    let m_l = marginal_lapse(lapse);
    let avg = (lo + hi) / 2.0;
    let top = (avg - lo) / (SQRT2 * erfinv((2.0 * (0.99 - m_l / 2.0) - m_l) / (1.0 - m_l) - 1.0));
    [top / steps, top]
}

pub struct Psi {
    pub x: Vec<f64>,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    pub delta: f64,
    pub prior: Vec<f64>,
    /// P(r = 0 | alpha, beta, x), index (a * B + b) * X + k. AGRT.py:133.
    pub lik0: Vec<f64>,
    pr0: Vec<f64>,
    pr1: Vec<f64>,
    pub expected_entropy: Vec<f64>,
    pub next_index: usize,
    pub n_ties: u32,
    pub n_updates: u32,
}

impl Psi {
    #[allow(clippy::too_many_arguments)]
    pub fn new(x: [f64; 2], alpha: [f64; 2], beta: [f64; 2], x_steps: usize, a_steps: usize, b_steps: usize, delta: f64) -> Psi {
        let x = linspace(x[0], x[1], x_steps);
        let alpha = linspace(alpha[0], alpha[1], a_steps);
        let beta = linspace(beta[0], beta[1], b_steps);
        let (na, nb, nx) = (alpha.len(), beta.len(), x.len());
        let prior = vec![1.0 / (na * nb) as f64; na * nb];
        let mut lik0 = vec![0.0; na * nb * nx];
        let d = delta;
        for a in 0..na {
            for b in 0..nb {
                let base = (a * nb + b) * nx;
                let (al, be) = (alpha[a], beta[b]);
                for k in 0..nx {
                    lik0[base + k] = (d / 2.0) + (1.0 - d) * norm_cdf((al - x[k]) / be);
                }
            }
        }
        let mut p = Psi { x, alpha, beta, delta, prior, lik0, pr0: vec![0.0; nx], pr1: vec![0.0; nx], expected_entropy: vec![0.0; nx],
                          next_index: 0, n_ties: 0, n_updates: 0 };
        p.update(None, None); // the constructor ends with update(None), as AGRT.py:311 does
        p
    }

    /// AGRT.py:140-158. `response`: Some(0) or Some(1) for the stimulus this object proposed last, None when the
    /// object is first set up. `forced`: the stimulus that was actually shown, when a recorded session is replayed.
    pub fn update(&mut self, response: Option<u8>, forced: Option<usize>) {
        let (nx, nab) = (self.x.len(), self.alpha.len() * self.beta.len());
        if let Some(r) = response {
            let k = forced.unwrap_or(self.next_index);
            let pr = if r == 0 { self.pr0[k] } else { self.pr1[k] };
            for ab in 0..nab {
                let l0 = self.lik0[ab * nx + k];
                self.prior[ab] = self.prior[ab] * (if r == 0 { l0 } else { 1.0 - l0 }) / pr;
            }
            self.n_updates += 1;
        }
        // P(r | x)
        self.pr0.fill(0.0);
        self.pr1.fill(0.0);
        for ab in 0..nab {
            let (p, base) = (self.prior[ab], ab * nx);
            for k in 0..nx {
                let l0 = self.lik0[base + k];
                self.pr0[k] += l0 * p;
                self.pr1[k] += (1.0 - l0) * p;
            }
        }
        // H(x, r) = -sum over (alpha, beta) of q log10 q, q = P(lambda | x, r); terms with q = 0 are 0 (AGRT.py:151)
        let (mut h0, mut h1) = (vec![0.0; nx], vec![0.0; nx]);
        for ab in 0..nab {
            let (p, base) = (self.prior[ab], ab * nx);
            if p == 0.0 {
                continue;
            }
            for k in 0..nx {
                let l0 = self.lik0[base + k];
                let (q0, q1) = (p * l0 / self.pr0[k], p * (1.0 - l0) / self.pr1[k]);
                if q0 > 0.0 {
                    h0[k] += q0 * libm::log10(q0);
                }
                if q1 > 0.0 {
                    h1[k] += q1 * libm::log10(q1);
                }
            }
        }
        // E[H(x)], then the x that minimises it; every candidate within TIE_TOL of the minimum is tied, the highest index wins
        let mut min = f64::INFINITY;
        for k in 0..nx {
            self.expected_entropy[k] = (-1.0 * h0[k]) * self.pr0[k] + (-1.0 * h1[k]) * self.pr1[k];
            if self.expected_entropy[k] < min {
                min = self.expected_entropy[k];
            }
        }
        let (mut best, mut n_near) = (0, 0);
        for k in 0..nx {
            if self.expected_entropy[k] <= min + TIE_TOL {
                best = k;
                n_near += 1;
            }
        }
        if n_near > 1 {
            self.n_ties += 1;
        }
        self.next_index = best;
    }

    /// Posterior means (alpha, beta). AGRT.py:161.
    pub fn estimate_lambda(&self) -> [f64; 2] {
        let (na, nb) = (self.alpha.len(), self.beta.len());
        let (mut al, mut be) = (0.0, 0.0);
        for a in 0..na {
            let (mut sa, mut sb) = (0.0, 0.0);
            for b in 0..nb {
                let p = self.prior[a * nb + b];
                sa += self.alpha[a] * p;
                sb += self.beta[b] * p;
            }
            al += sa;
            be += sb;
        }
        [al, be]
    }

    /// AGRT.py:163-171, with lapse. Returns [low, high]. The square root is INSIDE, as in the lab program (see psi.js).
    pub fn estimate_threshold(&self, thresh: f64, lam: [f64; 2]) -> [f64; 2] {
        let (d, s) = (self.delta, libm::sqrt(thresh));
        [lam[0] - lam[1] * SQRT2 * erfinv((2.0 * s - d) / (1.0 - d) - 1.0),
         lam[0] - lam[1] * SQRT2 * erfinv((2.0 * (1.0 - s) - d) / (1.0 - d) - 1.0)]
    }
}

// ---- the WebAssembly interface: plain functions over the module's memory; objects are numbered handles ----

static mut OBJECTS: Vec<Psi> = Vec::new();
static mut SCRATCH: [f64; 2] = [0.0; 2];

fn objects() -> &'static mut Vec<Psi> {
    // one thread, one page: the module is never entered twice at the same time
    unsafe { &mut *std::ptr::addr_of_mut!(OBJECTS) }
}

fn obj(h: u32) -> &'static mut Psi {
    &mut objects()[h as usize]
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_new(x_lo: f64, x_hi: f64, a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64, x_steps: u32, a_steps: u32, b_steps: u32, delta: f64) -> u32 {
    let p = Psi::new([x_lo, x_hi], [a_lo, a_hi], [b_lo, b_hi], x_steps as usize, a_steps as usize, b_steps as usize, delta);
    let v = objects();
    v.push(p);
    (v.len() - 1) as u32
}

/// response: 0, 1, or -1 for none; forced: a grid index, or -1 for the object's own proposal.
#[unsafe(no_mangle)]
pub extern "C" fn psi_update(h: u32, response: i32, forced: i32) {
    obj(h).update(if response < 0 { None } else { Some(response as u8) }, if forced < 0 { None } else { Some(forced as usize) });
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_next_index(h: u32) -> u32 {
    obj(h).next_index as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_n_ties(h: u32) -> u32 {
    obj(h).n_ties
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_n_updates(h: u32) -> u32 {
    obj(h).n_updates
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_delta(h: u32) -> f64 {
    obj(h).delta
}

/// Where an array of the object lives: 0 x, 1 alpha, 2 beta, 3 prior, 4 expected entropy, 5 likelihood table.
#[unsafe(no_mangle)]
pub extern "C" fn psi_array_ptr(h: u32, which: u32) -> *const f64 {
    let p = obj(h);
    match which { 0 => p.x.as_ptr(), 1 => p.alpha.as_ptr(), 2 => p.beta.as_ptr(), 3 => p.prior.as_ptr(), 4 => p.expected_entropy.as_ptr(), _ => p.lik0.as_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_array_len(h: u32, which: u32) -> u32 {
    let p = obj(h);
    (match which { 0 => p.x.len(), 1 => p.alpha.len(), 2 => p.beta.len(), 3 => p.prior.len(), 4 => p.expected_entropy.len(), _ => p.lik0.len() }) as u32
}

/// Two results are returned through this pair of numbers.
#[unsafe(no_mangle)]
pub extern "C" fn psi_pair_ptr() -> *const f64 {
    std::ptr::addr_of!(SCRATCH) as *const f64
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_estimate_lambda(h: u32) {
    unsafe { SCRATCH = obj(h).estimate_lambda() }
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_estimate_threshold(h: u32, thresh: f64, alpha: f64, beta: f64) {
    unsafe { SCRATCH = obj(h).estimate_threshold(thresh, [alpha, beta]) }
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_beta_range(lo: f64, hi: f64, steps: f64, lapse: f64) {
    unsafe { SCRATCH = beta_range(lo, hi, steps, lapse) }
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_norm_cdf(z: f64) -> f64 {
    norm_cdf(z)
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_erf(x: f64) -> f64 {
    erf(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_erfinv(y: f64) -> f64 {
    erfinv(y)
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_marginal_lapse(lapse: f64) -> f64 {
    marginal_lapse(lapse)
}

#[unsafe(no_mangle)]
pub extern "C" fn psi_sqrt(v: f64) -> f64 {
    libm::sqrt(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_cdf_and_its_inverse() {
        assert_eq!(norm_cdf(0.0), 0.5);
        assert!((norm_cdf(1.959963984540054) - 0.975).abs() < 2e-15); // the series' absolute error is about 1e-15
        assert!((norm_cdf(-6.0) / 9.865876450376946e-10 - 1.0).abs() < 1e-12); // the tail, by the continued fraction
        for y in [-0.9, -0.3, 1e-9, 0.5, 0.999] {
            assert!((erf(erfinv(y)) - y).abs() < 1e-15, "{y}");
        }
    }

    #[test]
    fn the_first_proposal_is_the_tie_rule_and_the_posterior_stays_a_distribution() {
        let d = marginal_lapse(0.08);
        let br = beta_range(-24.0, 24.0, 100.0, 0.08);
        let mut p = Psi::new([-24.0, 24.0], [-24.0, 24.0], br, 100, 100, 100, d);
        assert_eq!((p.next_index, p.n_ties), (50, 1)); // x and -x are tied on a symmetric prior: the higher index
        for r in [1u8, 0, 1, 1, 0, 0, 1] {
            p.update(Some(r), None);
        }
        assert!((p.prior.iter().sum::<f64>() - 1.0).abs() < 1e-12 && p.n_updates == 7);
        let lam = p.estimate_lambda();
        assert!(lam[0].abs() < 24.0 && lam[1] > br[0] && lam[1] < br[1]);
    }
}
