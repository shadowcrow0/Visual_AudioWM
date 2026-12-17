/* psi_reference.js: the two Psi procedures of the GRT calibration, in plain JavaScript.
 *
 * NOT LOADED BY THE PAGE ANY MORE. Until plan version 4 this file was online/grt_calib/psi.js. Since version 5 the page's
 * psi.js runs the same procedure compiled to WebAssembly (src/lib.rs, moved from this file statement by statement).
 * This file is kept as the reference the WebAssembly module is tested against (tests/test_grt_calib_psi.py) and for its
 * comments, which say why each formula is what it is.
 *
 * A port of the parts of AGRT.py (Glavan 2022, GPL-3; Psi method of Kontsevich & Tyler 1999) that the two calibration
 * blocks of GRTv3_ada_EN.py use, and nothing else:
 *   agrtPsiObject.__init__          AGRT.py:81-133   grids, uniform prior, the likelihood table P(r | alpha, beta, x)
 *   agrtPsiObject.update            AGRT.py:140-158  posterior, expected entropy of every candidate x, the next x
 *   agrtPsiObject.estimateLambda    AGRT.py:160-161  posterior means of alpha and beta
 *   agrtPsiObject.estimateThreshold AGRT.py:163-171  the two stimulus levels for a target accuracy
 *   AGRTHandler.__init__            AGRT.py:287-316  marginal lapse and the beta range, from the stimulus range
 * Like AGRT.py this file is under the GNU GPL v3 (a derived work).
 *
 * The same numbers as the Python are the point of this file, so the arithmetic follows the Python expression by
 * expression (same operands, same order) wherever IEEE doubles allow it:
 *   - np.linspace is `i * step + start`, last point = stop, and is reproduced bit for bit;
 *   - the likelihood for r = 1 is `1 - p0`, as in AGRT.py:133 ([0,1] + [1,-1] * p0);
 *   - the posterior is `(prior * likelihood) / P(r|x)`, in that order (AGRT.py:148).
 * What cannot be bit-identical: scipy's normal CDF, numpy's log10 and numpy's order of summation. The differences
 * are of the order of 1e-15 per term; tests/test_grt_calib_psi.py measures what that leaves in the estimates.
 *
 * ONE deliberate difference: the choice among (near-)equal expected entropies. AGRT.py:157 takes np.argmin, the first
 * exact minimum. On the very first trial the prior and the grid are symmetric, so x and -x are mathematically tied
 * and numpy's choice between them is decided by rounding noise (a difference of 6e-14 in a number near 3.4), which
 * need not come out the same on another machine or numpy build. Here every candidate within TIE_TOL of the minimum
 * counts as tied and the HIGHEST index wins. That reproduces what numpy does on the development machine (index 50,
 * the small positive x), and it does not depend on the browser's Math.log10. Genuine gaps seen in simulation are
 * 6e-10 or larger after the first trial, so the rule acts on the first trial only.
 *
 * Works in the browser (window.GrtPsi) and in node (module.exports), so the parity test can drive this very file. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.GrtPsiReference = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const TIE_TOL = 1e-12;
  const INV_SQRT_2PI = 0.3989422804014327;      // 1 / sqrt(2 pi)
  const TWO_OVER_SQRT_PI = 1.1283791670955126;  // 2 / sqrt(pi)

  /* Standard normal CDF with an ABSOLUTE error of about 1e-15, which is what the likelihood needs (it is never below
   * delta/2 = 0.02). No fitted coefficients, so there is nothing to mistype:
   *   |z| < 5.5 : 1/2 + phi(z) * (z + z^3/3 + z^5/(3*5) + ...)   all terms positive, summed until they stop mattering
   *   |z| >= 5.5: the tail by its continued fraction  Q(z) = phi(z) / (z + 1/(z + 2/(z + 3/...))). */
  function centre(a) {                           // Phi(a) - 1/2 for 0 <= a < 5.5, by the series
    const a2 = a * a;
    let term = a, sum = a;
    for (let n = 3; n < 2000; n += 2) {
      term *= a2 / n;
      const s = sum + term;
      if (s === sum) break;
      sum = s;
    }
    return INV_SQRT_2PI * Math.exp(-0.5 * a2) * sum;
  }
  function tail(a) {                             // P(Z > a) for a >= 5.5, by the continued fraction
    let f = a;
    for (let k = 60; k >= 1; k--) f = a + k / f;
    return INV_SQRT_2PI * Math.exp(-0.5 * a * a) / f;
  }
  function normCdf(z) {
    if (z !== z) return NaN;
    const a = Math.abs(z);
    const upper = a < 5.5 ? 0.5 - centre(a) : tail(a);      // P(Z > a)
    return z > 0 ? 1 - upper : upper;
  }

  /* erf from the same series, WITHOUT going through 1/2 - ...: near 0 that subtraction would leave erf(x) = 0 for every
   * small x, and the Newton steps of erfinv below would have nothing to work with. */
  function erf(x) {
    const a = Math.abs(x) * Math.SQRT2;
    const v = a < 5.5 ? 2 * centre(a) : 1 - 2 * tail(a);
    return x < 0 ? -v : v;
  }

  /* Inverse error function: Winitzki's closed form as a start, then Newton steps on erf (above). Used only for the
   * beta range and the final levels, i.e. for arguments well inside (-1, 1). */
  function erfinv(y) {
    if (!(y > -1 && y < 1)) return y === 1 ? Infinity : y === -1 ? -Infinity : NaN;
    if (y === 0) return 0;
    const a = 0.147, ln = Math.log(1 - y * y), t = 2 / (Math.PI * a) + ln / 2;
    let x = Math.sign(y) * Math.sqrt(Math.sqrt(t * t - ln / a) - t);
    for (let i = 0; i < 6; i++) {
      const dx = (erf(x) - y) / (TWO_OVER_SQRT_PI * Math.exp(-x * x));
      x -= dx;
      if (Math.abs(dx) <= 1e-16 * Math.abs(x)) break;
    }
    return x;
  }

  /* np.linspace(start, stop, num, endpoint=True): y = arange(num) * step + start, then y[-1] = stop. */
  function linspace(start, stop, num) {
    const out = new Float64Array(num), step = (stop - start) / (num - 1);
    for (let i = 0; i < num; i++) out[i] = i * step + start;
    out[num - 1] = stop;
    return out;
  }

  /* AGRTHandler.__init__, AGRT.py:288 and :295-303, for one dimension. */
  function marginalLapse(lapse) { return 1 - Math.sqrt(1 - lapse); }
  function betaRange(dimRange, steps, lapse) {
    const mL = marginalLapse(lapse), avg = (dimRange[0] + dimRange[1]) / 2;
    const hi = (avg - dimRange[0]) / (Math.SQRT2 * erfinv((2 * (0.99 - mL / 2) - mL) / (1 - mL) - 1));
    return [hi / steps, hi];
  }

  class Psi {
    /* cfg: { x: [lo, hi], alpha: [lo, hi], beta: [lo, hi], xSteps, aSteps, bSteps, delta }  (agrtPsiObject.__init__,
     * stepType 'lin', no prior given = uniform). The constructor ends with update(null), as AGRT.py:311 does. */
    constructor(cfg) {
      this.x = linspace(cfg.x[0], cfg.x[1], cfg.xSteps);
      this.alpha = linspace(cfg.alpha[0], cfg.alpha[1], cfg.aSteps);
      this.beta = linspace(cfg.beta[0], cfg.beta[1], cfg.bSteps);
      this.delta = cfg.delta;
      const A = this.A = this.alpha.length, B = this.B = this.beta.length, X = this.X = this.x.length;
      this.prior = new Float64Array(A * B).fill(1 / (A * B));
      // P(r = 0 | alpha, beta, x), index (a * B + b) * X + k. AGRT.py:133.
      const lik = this.lik0 = new Float64Array(A * B * X), d = this.delta;
      for (let a = 0; a < A; a++) for (let b = 0; b < B; b++) {
        const base = (a * B + b) * X, al = this.alpha[a], be = this.beta[b];
        for (let k = 0; k < X; k++) lik[base + k] = (d / 2) + (1 - d) * normCdf((al - this.x[k]) / be);
      }
      this.pr0 = new Float64Array(X); this.pr1 = new Float64Array(X);
      this.expectedEntropy = new Float64Array(X);
      this.nextIntensityIndex = null; this.nextIntensity = null;
      this.nTies = 0;          // how often the tie rule decided (expected: 1, the first trial)
      this.nUpdates = 0;
      this.update(null);
    }

    /* AGRT.py:140-158. response is 0 or 1 for the stimulus this object proposed last (nextIntensityIndex);
     * null only when the object is first set up. forcedIndex is for replaying a recorded session: the stimulus
     * that was actually shown, if it was not this object's own proposal. */
    update(response, forcedIndex) {
      const A = this.A, B = this.B, X = this.X, AB = A * B, lik = this.lik0, prior = this.prior;
      const pr0 = this.pr0, pr1 = this.pr1;
      if (response !== null && response !== undefined) {
        if (response !== 0 && response !== 1) throw new Error("Psi.update: response must be 0 or 1, got " + response);
        const k = (forcedIndex === null || forcedIndex === undefined) ? this.nextIntensityIndex : forcedIndex;
        const pr = response === 0 ? pr0[k] : pr1[k];
        for (let ab = 0; ab < AB; ab++) {
          const l0 = lik[ab * X + k];
          prior[ab] = prior[ab] * (response === 0 ? l0 : 1 - l0) / pr;
        }
        this.nUpdates++;
      }
      // P(r | x)
      pr0.fill(0); pr1.fill(0);
      for (let ab = 0; ab < AB; ab++) {
        const p = prior[ab], base = ab * X;
        for (let k = 0; k < X; k++) { const l0 = lik[base + k]; pr0[k] += l0 * p; pr1[k] += (1 - l0) * p; }
      }
      // H(x, r) = -sum over (alpha, beta) of q log10 q, q = P(lambda | x, r); terms with q = 0 are 0 (AGRT.py:151)
      const h0 = new Float64Array(X), h1 = new Float64Array(X);
      for (let ab = 0; ab < AB; ab++) {
        const p = prior[ab], base = ab * X;
        if (p === 0) continue;
        for (let k = 0; k < X; k++) {
          const l0 = lik[base + k];
          const q0 = p * l0 / pr0[k], q1 = p * (1 - l0) / pr1[k];
          if (q0 > 0) h0[k] += q0 * Math.log10(q0);
          if (q1 > 0) h1[k] += q1 * Math.log10(q1);
        }
      }
      // E[H(x)], then the x that minimises it
      const E = this.expectedEntropy;
      let min = Infinity;
      for (let k = 0; k < X; k++) { E[k] = (-1 * h0[k]) * pr0[k] + (-1 * h1[k]) * pr1[k]; if (E[k] < min) min = E[k]; }
      let best = -1, nNear = 0;
      for (let k = 0; k < X; k++) if (E[k] <= min + TIE_TOL) { best = k; nNear++; }
      if (nNear > 1) this.nTies++;
      this.nextIntensityIndex = best;
      this.nextIntensity = this.x[best];
    }

    /* Posterior means (alpha, beta). AGRT.py:161. */
    estimateLambda() {
      const A = this.A, B = this.B, prior = this.prior;
      let al = 0, be = 0;
      for (let a = 0; a < A; a++) {
        let sa = 0, sb = 0;
        for (let b = 0; b < B; b++) { const p = prior[a * B + b]; sa += this.alpha[a] * p; sb += this.beta[b] * p; }
        al += sa; be += sb;
      }
      return [al, be];
    }

    /* AGRT.py:163-171, with lapse. Returns [low, high]. Note the square root INSIDE: the caller
     * (estimateGRTintensities, AGRT.py:406) already passes sqrt(overall accuracy), so the per-dimension target is
     * overall^(1/4). That is what the lab program computes; it is reproduced here, not corrected. */
    estimateThreshold(thresh, lam) {
      const l = lam || this.estimateLambda(), d = this.delta, s = Math.sqrt(thresh);
      return [l[0] - l[1] * Math.SQRT2 * erfinv((2 * s - d) / (1 - d) - 1),
              l[0] - l[1] * Math.SQRT2 * erfinv((2 * (1 - s) - d) / (1 - d) - 1)];
    }
  }

  /* The two objects AGRTHandler builds (AGRT.py:307-316): stimulus range = alpha range = dimRange, `steps` points on
   * each of the three grids. betaRangeGiven lets the page pass the range the lab's own Python computed (written into
   * conditions.json by the generator) so the beta grid is bit-identical; it must agree with this file's own value. */
  function makeDimension(dimRange, steps, lapse, betaRangeGiven) {
    const own = betaRange(dimRange, steps, lapse);
    let br = own;
    if (betaRangeGiven) {
      for (let i = 0; i < 2; i++)
        if (Math.abs(betaRangeGiven[i] - own[i]) > 1e-12 * Math.abs(own[i]))
          throw new Error("psi.js: the beta range in the plan (" + betaRangeGiven + ") is not the one this file computes (" + own + ")");
      br = betaRangeGiven;
    }
    return new Psi({ x: dimRange, alpha: dimRange, beta: br, xSteps: steps, aSteps: steps, bSteps: steps, delta: marginalLapse(lapse) });
  }

  /* estimateGRTintensities (AGRT.py:406) for one dimension. */
  function grtIntensities(psi, overallAccuracy, lam) { return psi.estimateThreshold(Math.sqrt(overallAccuracy), lam); }

  return { Psi, makeDimension, grtIntensities, betaRange, marginalLapse, linspace, normCdf, erf, erfinv, TIE_TOL };
});
