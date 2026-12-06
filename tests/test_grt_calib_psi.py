"""online/grt_calib/psi.js must give the numbers AGRT.py gives.

The Python side is the lab's own handler, built by the lab program's own call (taken from GRTv3_ada_EN.py with ast,
see online/make_grt_calib_stimuli.py); the JavaScript side is the very file the page loads, run in node. Both are fed
the same 0/1 response sequences, four per dimension, 72 trials each (the length of a calibration block):
  obs_mid   a simulated observer near the middle of the range, answering the stimuli Psi proposes
  obs_edge  an observer with an off-centre threshold and a shallow slope
  coin      responses that ignore the stimulus (seeded coin flips)
  all_one   the same response 72 times: drives the posterior against the edge of the grid and into underflow
Compared on EVERY trial: the index and value of the proposed stimulus (exactly), the expected-entropy curve, and the
posterior means of alpha and beta; at the end, the two levels estimateGRTintensities returns.

Where the Python is not deterministic across machines. There is no random number in AGRT.py's Psi, but there is a
tie: on the first trial prior and grid are symmetric, so x and -x have the same expected entropy and np.argmin
(AGRT.py:157) picks whichever rounding noise makes smaller (measured here: 6e-14 apart). psi.js resolves anything
within TIE_TOL = 1e-12 of the minimum to the highest index. The test applies that same rule to the Python object's
own entropy array and, only if numpy picked another member of such a tie, points the object at the rule's choice
(two attributes are set; AGRT.py is not changed). On the development machine this never has to happen.

    python tests/test_grt_calib_psi.py        prints the numbers reached
"""
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "online"))
import make_grt_calib_stimuli as G  # noqa: E402

PSI_JS = os.path.join(ROOT, "online", "grt_calib", "psi.js")
N_TRIALS = 72
TIE_TOL = 1e-12

DRIVER = r"""
const G = require(process.argv[2]);
let s = "";
process.stdin.on("data", d => s += d).on("end", () => {
  const job = JSON.parse(s), out = { tie_tol: G.TIE_TOL, dims: {} };
  for (const [name, d] of Object.entries(job.dims)) {
    const res = { own_beta_range: G.betaRange(d.range, d.steps, job.lapse), runs: {} };
    for (const [label, seq] of Object.entries(d.sequences)) {
      const psi = G.makeDimension(d.range, d.steps, job.lapse, d.beta_range);
      if (!res.x) Object.assign(res, { delta: psi.delta, x: Array.from(psi.x), alpha: Array.from(psi.alpha), beta: Array.from(psi.beta) });
      const run = { idx: [], x: [], E: [], lam: [[psi.estimateLambda()[0], psi.estimateLambda()[1]]] };
      for (const r of seq) {
        run.idx.push(psi.nextIntensityIndex); run.x.push(psi.nextIntensity); run.E.push(Array.from(psi.expectedEntropy));
        psi.update(r);
        run.lam.push(psi.estimateLambda());
      }
      run.final = G.grtIntensities(psi, job.overall_acc, psi.estimateLambda());
      run.n_ties = psi.nTies;
      res.runs[label] = run;
    }
    out.dims[name] = res;
  }
  process.stdout.write(JSON.stringify(out));
});
"""


def rule_index(E):
    """psi.js's choice: the highest index within TIE_TOL of the minimum."""
    return int(np.flatnonzero(E <= E.min() + TIE_TOL)[-1])


def step(psi, response, log):
    """One trial on the Python object: note what it proposes (after the tie rule), then update it."""
    E = psi._expectedEntropyX.ravel().copy()
    k = rule_index(E)
    if k != int(psi.nextIntensityIndex):
        assert E[int(psi.nextIntensityIndex)] - E.min() <= TIE_TOL      # only ever a member of the same tie
        psi.nextIntensityIndex, psi.nextIntensity = k, psi.x[k]
        log["overrides"] += 1
    log["idx"].append(k); log["x"].append(float(psi.x[k])); log["E"].append(E)
    psi.update(int(response))
    log["lam"].append([float(v) for v in psi.estimateLambda()])


def observer(alpha, beta, lapse, seed):
    rng = np.random.default_rng(seed)
    return lambda x: int(rng.random() < lapse / 2 + (1 - lapse) * (1 - norm.cdf(alpha, x, beta)))     # AGRT.py:133, r = 1


def python_runs(fresh, half_range):
    """The four sequences on fresh copies of the lab's Psi object. Returns {label: (responses, log)}."""
    coin = np.random.default_rng(7)
    makers = {"obs_mid": observer(0.12 * half_range, 0.20 * half_range, 0.04, 1),
              "obs_edge": observer(-0.35 * half_range, 0.45 * half_range, 0.10, 2),
              "coin": lambda x: int(coin.integers(2)),
              "all_one": lambda x: 1}
    out = {}
    for label, respond in makers.items():
        psi = copy.deepcopy(fresh)
        log = dict(idx=[], x=[], E=[], lam=[[float(v) for v in psi.estimateLambda()]], overrides=0)
        seq = []
        for _ in range(N_TRIALS):
            r = respond(float(psi.x[rule_index(psi._expectedEntropyX.ravel())]))
            seq.append(r); step(psi, r, log)
        log["psi"] = psi
        out[label] = (seq, log)
    return out


def compare():
    """Runs both sides; returns the worst differences found (and asserts the exact ones)."""
    if shutil.which("node") is None:
        pytest.skip("node is not installed: psi.js cannot be run here")
    ns = G.lab_namespace(psi=True)
    agrt = ns["agrt"]
    dims = {"colour": (agrt._psi1, [-ns["_ARC_LIM"], ns["_ARC_LIM"]]), "sound": (agrt._psi2, [-ns["SNR_LIM"], ns["SNR_LIM"]])}
    py, job = {}, dict(lapse=ns["LAPSE"], overall_acc=ns["OVERALL_ACC"], dims={})
    for name, (psi, rng_) in dims.items():
        py[name] = python_runs(psi, rng_[1])
        job["dims"][name] = dict(range=[float(rng_[0]), float(rng_[1])], steps=len(psi.x), beta_range=[float(psi.beta[0]), float(psi.beta[-1])],
                                 sequences={label: seq for label, (seq, _) in py[name].items()})
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        drv = os.path.join(tmp, "driver.js")
        with open(drv, "w") as f:
            f.write(DRIVER)
        js = json.loads(subprocess.run(["node", drv, PSI_JS], input=json.dumps(job), capture_output=True, text=True, check=True).stdout)
    assert js["tie_tol"] == TIE_TOL
    report = {}
    for name, (psi, rng_) in dims.items():
        j = js["dims"][name]
        # the grids and the lapse are bit-identical; the beta range psi.js computes by itself agrees to rounding
        assert j["delta"] == float(psi.delta)
        assert np.array_equal(np.array(j["x"]), psi.x) and np.array_equal(np.array(j["alpha"]), psi.alpha) and np.array_equal(np.array(j["beta"]), psi.beta)
        own = np.array(j["own_beta_range"]); ref = np.array([psi.beta[0], psi.beta[-1]])
        beta_rel = float(np.max(np.abs(own - ref) / ref))
        assert beta_rel < 1e-12
        for label, (seq, log) in py[name].items():
            r = j["runs"][label]
            assert r["idx"] == log["idx"], f"{name}/{label}: proposed stimulus differs at trial {next(i for i, (a, b) in enumerate(zip(r['idx'], log['idx'])) if a != b) + 1}"
            assert r["x"] == log["x"]                                      # the same doubles, not merely close
            dE = float(np.max(np.abs(np.array(r["E"]) - np.array(log["E"]))))
            lam_js, lam_py = np.array(r["lam"]), np.array(log["lam"])
            d_alpha = float(np.max(np.abs(lam_js[:, 0] - lam_py[:, 0])))
            d_beta = float(np.max(np.abs(lam_js[:, 1] - lam_py[:, 1]) / lam_py[:, 1]))
            lam = tuple(log["psi"].estimateLambda())
            fin_py = np.array(log["psi"].estimateThreshold(np.sqrt(ns["OVERALL_ACC"]), lam), dtype=float)    # = estimateGRTintensities, one dimension (AGRT.py:406)
            d_final = float(np.max(np.abs(np.array(r["final"]) - fin_py)))
            gaps = [float(np.sort(e)[1] - np.sort(e)[0]) for e in log["E"]]
            report[(name, label)] = dict(n=len(seq), ones=int(sum(seq)), distinct_x=len(set(log["idx"])), dE=dE, d_alpha=d_alpha, d_beta_rel=d_beta, d_final=d_final,
                                         first_gap=gaps[0], min_gap_later=min(gaps[1:]), py_overrides=log["overrides"], js_ties=r["n_ties"], beta_range_rel=beta_rel,
                                         alpha=float(lam[0]), beta=float(lam[1]), final=[float(v) for v in fin_py])
    return report


@pytest.fixture(scope="module")
def report():
    return compare()


def test_every_sequence_proposes_the_same_stimulus_on_every_trial(report):
    assert len(report) == 8 and all(v["n"] == N_TRIALS for v in report.values())       # 4 sequences x 2 dimensions; equality itself is asserted in compare()
    assert all(v["distinct_x"] >= 2 for v in report.values())


def test_estimates_agree_to_rounding(report):
    for key, v in report.items():
        # reached on the development machine: 1.4e-14, 3.6e-14, 3.7e-15, 1.4e-14; the limits leave room for another CPU or numpy build
        assert v["dE"] < 1e-11, (key, v)                 # expected entropy, a number near 3
        assert v["d_alpha"] < 1e-11, (key, v)            # alpha in stimulus units (dE00 or dB), on every trial
        assert v["d_beta_rel"] < 1e-11, (key, v)         # beta, relative
        assert v["d_final"] < 1e-11, (key, v)            # the two final levels


def test_the_first_trial_is_the_only_tie(report):
    """The premise of the tie rule: x and -x tie on trial 1 (within rounding noise), and never again that closely."""
    for key, v in report.items():
        assert v["first_gap"] < TIE_TOL, (key, v)
        assert v["min_gap_later"] > 100 * max(v["dE"], 1e-15), (key, v)   # later gaps are far above what the two implementations differ by
        assert v["js_ties"] == 1, (key, v)


def test_normal_cdf_and_erfinv_against_scipy():
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    from scipy.special import erfinv
    z = np.concatenate([np.linspace(-40, 40, 1601), np.array([-5.5, 5.5, 5.4999999, -1e-300, 0.0, 1e-9, 37.9, 300.0, -300.0])])
    y = np.concatenate([np.linspace(-0.999, 0.999, 401), np.array([0.9791, 1e-12, -0.5])])
    code = "const G=require(process.argv[1]);const j=JSON.parse(process.argv[2]);process.stdout.write(JSON.stringify({c:j.z.map(G.normCdf),e:j.y.map(G.erfinv)}))"
    got = json.loads(subprocess.run(["node", "-e", code, PSI_JS, json.dumps(dict(z=z.tolist(), y=y.tolist()))], capture_output=True, text=True, check=True).stdout)
    assert np.max(np.abs(np.array(got["c"]) - norm.cdf(z))) < 2e-15
    ref = erfinv(y)
    assert np.max(np.abs(np.array(got["e"]) - ref) / np.maximum(np.abs(ref), 1e-300)) < 1e-13


if __name__ == "__main__":
    rep = compare()
    print(f"{'dimension':7s} {'sequence':9s} {'1s':>3s} {'x used':>6s} {'max|dE|':>9s} {'max|d alpha|':>12s} {'max rel d beta':>14s} {'max|d final|':>12s} {'gap t1':>9s} {'min gap later':>13s} {'py overrides':>12s}   alpha   beta   final levels")
    for (name, label), v in rep.items():
        print(f"{name:7s} {label:9s} {v['ones']:3d} {v['distinct_x']:6d} {v['dE']:9.1e} {v['d_alpha']:12.1e} {v['d_beta_rel']:14.1e} {v['d_final']:12.1e} {v['first_gap']:9.1e} {v['min_gap_later']:13.1e} {v['py_overrides']:12d}"
              f"   {v['alpha']:+6.2f} {v['beta']:6.2f}   {v['final'][0]:+6.2f} {v['final'][1]:+6.2f}")
    print("stimulus index and value identical on all", sum(v["n"] for v in rep.values()), "trials;",
          "worst: dE", f"{max(v['dE'] for v in rep.values()):.1e}", "| alpha", f"{max(v['d_alpha'] for v in rep.values()):.1e}",
          "| beta (rel)", f"{max(v['d_beta_rel'] for v in rep.values()):.1e}", "| final levels", f"{max(v['d_final'] for v in rep.values()):.1e}",
          "| beta range computed by psi.js itself (rel)", f"{max(v['beta_range_rel'] for v in rep.values()):.1e}")
