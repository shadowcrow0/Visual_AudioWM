"""Compare the WebAssembly calibration fit (online/sft_fit_wasm/) with the lab's PyMC fit, on the same trials.

    python online/sft_fit_compare.py --logp                      # the model: log density and gradient, point by point
    python online/sft_fit_compare.py --fit [--out PATH.json] [--quick]   # the result: L, H and the parameters
    python online/sft_fit_compare.py --fit --only yycy:colour --seeds 8  # one data set, 8 seeds for each engine

--logp   builds the lab's PyMC model (adaptivesft.models_v2.build_model, link ogival, L estimated, b0) for each data
         set and evaluates its log density and gradient at random unconstrained points; the WebAssembly module is
         given the same points. Both are the same function. They agree to about 1e-8, not to rounding (1e-15), and
         the reason is in PyMC's formula, not in the module: PyMC takes the log survival of the losing accumulator
         as log1mexp(logcdf), which loses digits where the cdf is close to 1 (and is -inf beyond about 8 SD). So a
         third, independent value is computed here with scipy's norm.logsf (accurate in the tail); the module must
         agree with THAT one to rounding.
--fit    runs adaptive_vawm_EN.fit_points (PyMC + nutpie, the lab's FIT_KW) with several seeds and the WebAssembly fit
         with several seeds on every data set, and reports the two psychometric points and the parameter medians. Two
         samplers do not give the same draws; what can be asked is whether the difference between the two engines is
         of the size of the difference between two seeds of one engine.

Data sets: every data/*_simple_calib_trials.csv (lab sessions, the lab's own trial selection), and simulated observers
(the race model itself, adaptivesft.models_v2.race_random) with known parameters. Needs PyMC, the adaptiveSFT package
next to this repository, and node.
"""
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
from adaptive_vawm_EN import CALIB_BIAS, CALIB_LINK, CALIB_PLATEAU, LEVELS_AUDIO, LEVELS_COLOUR, fit_points, load_full_package, to_model_units  # noqa: E402
import fit_sft_calib as F  # noqa: E402

WASM_DIR = os.path.join(HERE, "sft_fit_wasm")
LEVELS = dict(colour=LEVELS_COLOUR, audio=LEVELS_AUDIO)
ORDER = ["mu", "varZ_log__", "psi_interval__", "slope_log__", "midpoint", "L_log__", "b0"]     # the module's theta, by PyMC's names


def node(calls):
    r = subprocess.run(["node", os.path.join(WASM_DIR, "run_node.js")], input=json.dumps(dict(calls=calls)), capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads(r.stdout)


def lab_sets():
    """(name, dim, xs, rts, corrects) for every calibration file in data/, selected as the lab selects."""
    K = F.lab_header()
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "*_simple_calib_trials.csv"))):
        name = os.path.basename(path)[:-len("_simple_calib_trials.csv")]
        with open(path, encoding="utf-8") as f:
            rows = [dict(dim=r["dim"], other=r["other"], is_match=int(r["is_match"]), key=r["key"] or None, x=float(r["x"]), rt=F.num(r["rt"]),
                         correct=None if r["correct"] == "" else int(float(r["correct"]))) for r in csv.DictReader(f)]
        for dim in ("colour", "audio"):
            use = [r for r in rows if r["dim"] == dim and r["other"] == "T" and not r["is_match"] and r["key"] is not None and K["RT_MIN"] <= r["rt"] <= K["RT_MAX"]]
            if len(use) >= 12 and len({r["correct"] for r in use}) == 2:
                out.append((name, dim, [r["x"] for r in use], [r["rt"] for r in use], [r["correct"] for r in use]))
    return out


def simulated_sets():
    """Observers that ARE the model: known b0, slope, midpoint, L; 5 trials at each of the lab's 6 levels (30 trials, as
    a calibration block gives) and one with 4 times as many."""
    from adaptivesft.models_v2 import race_random
    out = []
    for name, dim, p, reps in (("sim_colour_typical", "colour", dict(mu=0.2, s=0.6, psi=0.25, b0=-0.9, slope=0.8, mid=1.6, L=3.6), 5),
                               ("sim_colour_120trials", "colour", dict(mu=0.2, s=0.6, psi=0.25, b0=-0.9, slope=0.8, mid=1.6, L=3.6), 20),
                               ("sim_audio_shallow", "audio", dict(mu=0.3, s=0.8, psi=0.3, b0=-0.5, slope=1.2, mid=1.8, L=2.4), 5)):
        rng = np.random.default_rng(20261217)
        xs = np.repeat(np.array(LEVELS[dim], dtype=float), reps)
        u = np.array([to_model_units(dim, v) for v in xs])
        d = p["b0"] + 0.5 * p["L"] / (1 + np.exp(-p["slope"] * (u - p["mid"])))
        t1 = p["psi"] + np.exp(rng.normal(p["mu"] - d, p["s"]))          # accumulator "different" (the correct answer on these trials)
        t2 = p["psi"] + np.exp(rng.normal(p["mu"] + d, p["s"]))
        rt, correct = np.minimum(t1, t2), (t1 < t2).astype(int)
        keep = (rt >= 0.15) & (rt <= 3.0)
        frac = -p["b0"] / (0.5 * p["L"])
        truth = dict(x50=(p["mid"] + np.log(frac / (1 - frac)) / p["slope"]), plateau=p["mid"] + np.log(CALIB_PLATEAU / (1 - CALIB_PLATEAU)) / p["slope"])
        scale = 10.0 if dim == "colour" else 1.0
        out.append((name, dim, [float(v) for v in xs[keep]], [float(v) for v in rt[keep]], [int(v) for v in correct[keep]],
                    dict(low=truth["x50"] * scale, high=truth["plateau"] * scale)))
    return out


def reference_logp(u, rts, cs, th):
    """The model's log density at the unconstrained point th, written out with scipy (norm.logsf for the survival)."""
    from scipy.stats import norm
    mu, s, sg, slope, mid, L, b0 = th[0], np.exp(th[1]), 1 / (1 + np.exp(-th[2])), np.exp(th[3]), th[4], np.exp(th[5]), th[6]
    u, rts, k = np.asarray(u, float), np.asarray(rts, float), 2.0 * np.asarray(cs, float) - 1.0
    psi = rts.min() * sg
    lp = norm.logpdf(mu, 0, 1) + (np.log(0.1) - 2 * th[1] - 0.1 / s + th[1]) + (np.log(sg) + np.log1p(-sg))
    lp += (0.5 * np.log(2 / np.pi) - np.log(2.0) - slope ** 2 / 8 + th[3]) + norm.logpdf(mid, 0, 2)
    lp += (0.5 * np.log(2 / np.pi) - np.log(10.0) - L ** 2 / 200 + th[5]) + norm.logpdf(b0, 0, 2)
    d = b0 + 0.5 * L / (1 + np.exp(-slope * (u - mid)))
    lt = np.log(rts - psi)
    return float(lp + np.sum(norm.logpdf((lt - (mu - d * k)) / s) - lt - np.log(s) + norm.logsf((lt - (mu + d * k)) / s)))


def check_logp(sets, n_points=40):
    load_full_package()
    from adaptivesft.models import make_data
    from adaptivesft.models_v2 import build_model
    worst = dict(logp=0.0, grad=0.0, ref=0.0)
    for name, dim, xs, rts, cs, *_ in sets:
        data = make_data([to_model_units(dim, x) for x in xs], rts, cs)
        model, info = build_model(data, link=CALIB_LINK, L="estimate", bias=CALIB_BIAS)
        names = [v.name for v in model.value_vars]
        assert sorted(names) == sorted(ORDER), names
        f_logp, f_dlogp = model.compile_logp(), model.compile_dlogp()
        rng = np.random.default_rng(1)
        ip = model.initial_point()
        centre = np.array([float(ip[k]) for k in ORDER])
        pts = [centre] + [centre + rng.uniform(-1.5, 1.5, size=len(ORDER)) for _ in range(n_points - 1)]
        u = [to_model_units(dim, x) for x in xs]
        res = node([dict(fn="logp", args=[u, list(rts), [float(c) for c in cs], [float(v) for v in th]]) for th in pts])
        d_logp, d_grad, d_ref, used = 0.0, 0.0, 0.0, 0
        for th, r in zip(pts, res):
            point = {k: np.array(v) for k, v in zip(ORDER, th)}
            own = reference_logp(u, rts, cs, th)                # scipy, every point (finite everywhere)
            d_ref = max(d_ref, abs(float(r["logp"]) - own) / (1 + abs(own)))
            ref = float(f_logp(point))
            if not np.isfinite(ref):                       # PyMC's log1mexp(logcdf) is -inf far in the tail; the module is finite there (src/lib.rs)
                continue
            g = np.asarray(f_dlogp(point), dtype=float)
            g = np.array([g[names.index(k)] for k in ORDER])
            if not np.all(np.isfinite(g)):
                continue
            used += 1
            d_logp = max(d_logp, abs(float(r["logp"]) - ref) / (1 + abs(ref)))
            d_grad = max(d_grad, float(np.max(np.abs(np.array(r["grad"], dtype=float) - g) / (1 + np.abs(g)))))
        worst["logp"], worst["grad"], worst["ref"] = max(worst["logp"], d_logp), max(worst["grad"], d_grad), max(worst["ref"], d_ref)
        print(f"  {name:38s} {dim:6s} n={len(xs):3d}  largest relative difference:  module vs scipy ({n_points} points) {d_ref:.1e}   "
              f"module vs PyMC ({used} points where PyMC is finite) logp {d_logp:.1e}  gradient {d_grad:.1e}")
    print(f"over all data sets: module vs scipy {worst['ref']:.1e};  module vs PyMC logp {worst['logp']:.1e}, gradient {worst['grad']:.1e}")
    return worst


def check_fit(sets, quick, out_path, pymc_seeds=(42, 7), wasm_seeds=(42, 7, 1, 2, 3)):
    K = F.lab_header()
    fit_kw = dict(K["FIT_KW_QUICK"] if quick else K["FIT_KW"])
    opt = dict(tune=fit_kw["tune"], draws=fit_kw["draws"], chains=fit_kw["chains"], target_accept=fit_kw.get("target_accept", 0.9))
    report = []
    for name, dim, xs, rts, cs, *rest in sets:
        truth = rest[0] if rest else None
        py = []
        for seed in pymc_seeds:
            t0 = time.time()
            r = fit_points(xs, rts, cs, dim, LEVELS[dim], dict(fit_kw, random_seed=seed))
            py.append(dict(seed=seed, seconds=round(time.time() - t0, 1), low=r["low"], high=r["high"], in_range=r["in_range"], warnings=r["warnings"],
                           x50=r["extra"]["x50_median"], plateau=r["extra"]["plateau_median"], x50_unsolved=r["extra"]["x50_unsolved"],
                           params=r["extra"]["params"], varZ=r["extra"]["varZ"], divergences=r["extra"]["divergences"]))
        ws = node([dict(fn="fitPoints", args=dict(xs=xs, rts=rts, corrects=cs, dim=dim, levels=LEVELS[dim], seed=s, **opt)) for s in wasm_seeds])
        wa = [dict(seed=s, seconds=round(float(r["extra"]["fit_seconds"]), 2), low=r["low"], high=r["high"], in_range=r["in_range"], warnings=r["warnings"],
                   x50=float(r["extra"]["x50_median"]), plateau=float(r["extra"]["plateau_median"]), x50_unsolved=r["extra"]["x50_unsolved"],
                   params=r["extra"]["params"], varZ=r["extra"]["varZ"], divergences=r["extra"]["divergences"], rhat_max=r["extra"]["rhat_max"]) for s, r in zip(wasm_seeds, ws)]
        report.append(dict(name=name, dim=dim, n=len(xs), truth=truth, pymc=py, wasm=wa))
        m = lambda rows, k: float(np.mean([r[k] for r in rows]))                               # noqa: E731
        sd = lambda rows, k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else float("nan")   # noqa: E731
        print(f"{name:38s} {dim:6s} n={len(xs):3d}  L: PyMC {m(py, 'low'):7.2f}  wasm {m(wa, 'low'):7.2f} (sd over seeds {sd(wa, 'low'):.2f})   "
              f"H: PyMC {m(py, 'high'):7.2f}  wasm {m(wa, 'high'):7.2f} (sd {sd(wa, 'high'):.2f})   "
              f"time PyMC {m(py, 'seconds'):.0f} s, wasm {m(wa, 'seconds'):.1f} s" + (f"   truth L {truth['low']:.2f} H {truth['high']:.2f}" if truth else ""), flush=True)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dict(fit_kw={k: v for k, v in fit_kw.items()}, pymc_seeds=list(pymc_seeds), wasm_seeds=list(wasm_seeds), sets=report), f, ensure_ascii=False, indent=1)
        print("wrote", out_path)
    return report


if __name__ == "__main__":
    if not ({"--logp", "--fit"} & set(sys.argv)):
        raise SystemExit(__doc__)
    load_full_package()
    sets = lab_sets() + simulated_sets()
    if "--only" in sys.argv:                               # --only NAME:DIM[,NAME:DIM...]   a few data sets
        want = sys.argv[sys.argv.index("--only") + 1].split(",")
        sets = [s for s in sets if f"{s[0]}:{s[1]}" in want]
    seeds = None
    if "--seeds" in sys.argv:                              # --seeds N   N seeds for each engine (default: 2 for PyMC, 5 for the module)
        seeds = tuple(range(101, 101 + int(sys.argv[sys.argv.index("--seeds") + 1])))
    if "--logp" in sys.argv:
        check_logp(sets)
    if "--fit" in sys.argv:
        check_fit(sets, "--quick" in sys.argv, sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None,
                  **({} if seeds is None else dict(pymc_seeds=seeds, wasm_seeds=seeds)))
