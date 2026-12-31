/* sft_fit.js: the SFT calibration fit in the browser (DECISIONS 41).
 *
 * The numbers are computed by sft_fit.wasm (src/lib.rs: the lab's model and the nuts-rs sampler, compiled to
 * WebAssembly). This file only (1) loads the module, (2) copies the trials in and the summary out, and (3) applies the
 * lab's rules for turning the two posterior medians into the levels L and H: a port of the lines of
 * adaptive_vawm_EN.py `fit_points` that follow the fit (unit conversion, what to do when a point does not exist or lies
 * outside the tested levels) and of the warnings of adaptivesft/salience.py `find_points` / `_pack`.
 *
 *   const fit = await SftFit.load("sft_fit.wasm");           // a URL, or the bytes (ArrayBuffer / Uint8Array)
 *   const res = fit.fitPoints({ xs, rts, corrects, dim: "colour", levels: [8, 14, 20, 28, 45, 70] });
 *   res.low, res.high, res.in_range, res.warnings, res.extra  // the fields the lab writes into <id>_simple_calib.json
 *
 * xs in stimulus units (dE00 for "colour", d' for "audio"), rts in seconds, corrects 0 / 1: the trials already
 * selected as the lab selects them (SFT_WM_nochange_EN.py: other dimension = target, not a match, answered,
 * RT_MIN <= rt <= RT_MAX). Defaults are the lab's: 4 chains of 1000 tuning + 1000 kept draws, target acceptance 0.95
 * (FIT_KW), plateau 0.9 (CALIB_PLATEAU). The fit is deterministic given `seed`.
 *
 * The module needs four WASI functions and nothing else; they are given below (no environment, no files, writes are
 * dropped). Works in the browser (window.SftFit) and in node (module.exports). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.SftFit = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DEFAULTS = { tune: 1000, draws: 1000, chains: 4, target_accept: 0.95, plateau: 0.9, seed: 42 };
  const UNITS = { colour: { scale: 10.0, shift: 0.0 }, audio: { scale: 1.0, shift: 0.0 } };   // to_model_units: colour dE / 10; audio d' + AUDIO_SHIFT (0)
  const PARAMS = ["mu", "varZ", "psi", "slope", "midpoint", "L", "b0"];                        // one draw, in this order
  const OUT = ["status", "n_draws", "divergences", "x50_median", "x50_q05", "x50_q95", "x50_unsolved",
               "plateau_median", "plateau_q05", "plateau_q95", "plateau_unsolved",
               "b0", "slope", "midpoint", "A", "varZ", "mu", "psi", "frac_b0_ge0", "frac_never_50", "rhat_max", "min_rt", "gradient_evals", "dim"];

  const toModel = (dim, v) => dim === "colour" ? v / UNITS[dim].scale : v + UNITS[dim].shift;
  const fromModel = (dim, v) => dim === "colour" ? v * UNITS[dim].scale : v - UNITS[dim].shift;

  /* The lines of adaptive_vawm_EN.py `fit_points` that follow the fit: from the summary of the draws (model units, the
   * names of OUT) to the levels L (50 % point) and H (plateau) in stimulus units, with the lab's rules for points that
   * do not exist or lie outside the tested levels, and the warnings of find_points / _pack in their order. No arithmetic
   * beyond the unit conversion; tests/test_sft_fit_wasm.py runs the Python lines on the same numbers. */
  function pointsFromSummary(s, dim, levels, nUsed) {
    const back = v => fromModel(dim, v);
    const py = v => Number.isInteger(v) ? v.toFixed(1) : String(v);                 // how Python prints a float
    const pct = (v, d) => (100 * v).toFixed(d) + "%";
    const plateau = s.settings ? s.settings.plateau : DEFAULTS.plateau;
    const warnings = [];
    // find_points: first the note on b0, then _pack("high"), then _pack("low")
    if (s.frac_b0_ge0 > 0.5) warnings.push("low: 多數 draw 的 b0 ≥ 0 —— 強度 0 就偏答「不一樣」，50% 點在最低層級以下");
    else if (s.frac_never_50 > 0.5) warnings.push("low: 多數 draw 的 −b0 ≥ A —— 曲線到頂也不到 50%");
    [["high", s.plateau_unsolved], ["low", s.x50_unsolved]].forEach(([name, dropped]) => {
      if (dropped > 0.05) warnings.push(`${name}: ${pct(dropped, 1)} 的 draw 無解被丟掉（R :279 的 na.rm=TRUE 不會告訴你這件事）`);
    });
    const loLim = Math.min(...levels), hiLim = Math.max(...levels);
    let low = back(s.x50_median), high = back(s.plateau_median);
    if (!Number.isFinite(low)) { warnings.push(`no 50 % point (${pct(s.x50_unsolved, 0)} of draws unsolvable); L set to the lowest level ${py(loLim)}`); low = loLim; }
    if (!Number.isFinite(high)) { warnings.push(`no plateau (${pct(s.plateau_unsolved, 0)} of draws unsolvable); H set to the highest level ${py(hiLim)}`); high = hiLim; }
    const in_range = loLim <= low && low < high && high <= hiLim;
    if (!in_range) {
      warnings.push(`fitted L=${low.toFixed(2)} H=${high.toFixed(2)} outside [${py(loLim)}, ${py(hiLim)}] or reversed; clipped`);
      low = Math.min(Math.max(low, loLim), hiLim); high = Math.min(Math.max(high, loLim), hiLim);
      if (low >= high) high = hiLim;
    }
    const extra = {
      method: "lnrm_ogival+b0", rule: `points(x50, plateau${String(plateau)})`,
      x50_median: back(s.x50_median), x50_ci90: [back(s.x50_q05), back(s.x50_q95)], x50_unsolved: s.x50_unsolved,
      plateau_median: back(s.plateau_median), plateau_ci90: [back(s.plateau_q05), back(s.plateau_q95)], plateau_unsolved: s.plateau_unsolved,
      params: { b0: s.b0, slope: s.slope, midpoint: s.midpoint, A: s.A }, varZ: s.varZ, divergences: s.divergences, n_used: nUsed,
    };
    return { high, low, in_range, warnings, extra };
  }

  async function load(source) {
    let bytes = source;
    if (typeof source === "string") {
      const r = await fetch(source);
      if (!r.ok) throw new Error("sft_fit: " + source + " could not be loaded (the server answered " + r.status + ")");
      bytes = await r.arrayBuffer();
    }
    let memory = null;
    const u32 = () => new Uint32Array(memory.buffer);
    const wasi = {
      environ_sizes_get: (count, size) => { u32()[count >> 2] = 0; u32()[size >> 2] = 0; return 0; },
      environ_get: () => 0,
      fd_write: (fd, iovs, n, written) => { let total = 0; for (let i = 0; i < n; i++) total += u32()[(iovs >> 2) + 2 * i + 1]; u32()[written >> 2] = total; return 0; },
      proc_exit: code => { throw new Error("sft_fit: the module stopped (code " + code + ")"); },
    };
    const { instance } = await WebAssembly.instantiate(bytes, { wasi_snapshot_preview1: wasi });
    const ex = instance.exports;
    memory = ex.memory;
    if (typeof ex._initialize === "function") ex._initialize();
    const f64 = () => new Float64Array(memory.buffer);
    const put = values => { const p = ex.sft_alloc(values.length); f64().set(values, p >> 3); return p; };

    /* The fit in MODEL units. Returns the summary by name, and the draws when opt.keepDraws is set. */
    function fitRaw(x, rt, correct, opt) {
      const o = Object.assign({}, DEFAULTS, opt || {});
      const n = x.length;
      if (rt.length !== n || correct.length !== n || n < 2) throw new Error("sft_fit: x, rt and correct must have the same length (at least 2)");
      if (rt.some(v => !(v > 0)) || correct.some(v => v !== 0 && v !== 1)) throw new Error("sft_fit: rt must be positive and correct 0 or 1");
      const px = put(x), prt = put(rt), pc = put(correct), pout = ex.sft_alloc(OUT.length);
      const t0 = (typeof performance !== "undefined" ? performance : Date).now();
      const status = ex.sft_fit(px, prt, pc, n, o.tune, o.draws, o.chains, o.target_accept, o.seed >>> 0, o.plateau, pout);
      const seconds = ((typeof performance !== "undefined" ? performance : Date).now() - t0) / 1000;
      const vals = Array.from(f64().subarray(pout >> 3, (pout >> 3) + OUT.length));
      [[px, n], [prt, n], [pc, n], [pout, OUT.length]].forEach(([p, len]) => ex.sft_free(p, len));
      if (status !== 0) throw new Error("sft_fit: the sampler could not run on these trials");
      const s = {}; OUT.forEach((k, i) => { s[k] = vals[i]; });
      s.seconds = seconds; s.settings = o;
      if (o.keepDraws) { const p = ex.sft_draws_ptr() >> 3; s.draws = Array.from(f64().subarray(p, p + ex.sft_draws_len())); s.params = PARAMS; }
      return s;
    }

    /* Log posterior density and gradient at one unconstrained point (for checking the model against PyMC). */
    function logp(x, rt, correct, theta) {
      const n = x.length, px = put(x), prt = put(rt), pc = put(correct), pth = put(theta), pg = ex.sft_alloc(PARAMS.length);
      const value = ex.sft_logp(px, prt, pc, n, pth, pg);
      const grad = Array.from(f64().subarray(pg >> 3, (pg >> 3) + PARAMS.length));
      [[px, n], [prt, n], [pc, n], [pth, PARAMS.length], [pg, PARAMS.length]].forEach(([p, len]) => ex.sft_free(p, len));
      return { logp: value, grad };
    }

    /* adaptive_vawm_EN.py fit_points: the fit, then the lab's rules (pointsFromSummary below). */
    function fitPoints(args) {
      const u = UNITS[args.dim];
      if (!u) throw new Error("sft_fit: dim must be 'colour' or 'audio'");
      const s = fitRaw(args.xs.map(v => toModel(args.dim, v)), args.rts, args.corrects, args);
      const out = pointsFromSummary(s, args.dim, args.levels, args.xs.length);
      Object.assign(out.extra, { engine: "sft_fit.wasm (nuts-rs)", rhat_max: s.rhat_max, gradient_evals: s.gradient_evals, fit_seconds: s.seconds,
        fit_kw: { tune: s.settings.tune, draws: s.settings.draws, chains: s.settings.chains, target_accept: s.settings.target_accept, seed: s.settings.seed } });
      if (args.keepDraws) { out.draws = s.draws; out.params = s.params; }
      return out;
    }

    return { fitRaw, fitPoints, logp, PARAMS, OUT, DEFAULTS };
  }

  return { load, pointsFromSummary, DEFAULTS, UNITS, PARAMS, OUT };
});
