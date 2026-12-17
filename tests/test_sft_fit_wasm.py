"""online/sft_fit_wasm/: the SFT calibration fit compiled to WebAssembly must be the lab's fit.

The lab fits with PyMC (adaptive_vawm_EN.fit_points). The module is the same model written by hand and the sampler
library under nutpie. What is checked, from the inside out:

  * the log density: against an independent formula (scipy, accurate in the tail) to rounding;
  * the sampler's result: the same seed gives the same numbers, in node and in headless Chromium to the last bit;
    a simulated observer's two points are recovered; PyMC on the same trials gives the same L and H within what two
    seeds of one engine differ by;
  * the rules that turn the two medians into levels (sft_fit.js pointsFromSummary): the lab's own lines, run on the
    same numbers, give the same result, warnings included;
  * the files: the module in the repository is the one its checksum file names, and it imports only the four functions
    sft_fit.js supplies.

online/sft_fit_compare.py is the long version of the PyMC comparison (every data set, several seeds).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WASM_DIR = os.path.join(ROOT, "online", "sft_fit_wasm")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "online"))

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed: the module cannot be run here")

LEVELS = dict(colour=[8.0, 14.0, 20.0, 28.0, 45.0, 70.0], audio=[0.4, 0.9, 1.5, 2.3, 3.3, 4.5])


def node(calls):
    r = subprocess.run(["node", os.path.join(WASM_DIR, "run_node.js")], input=json.dumps(dict(calls=calls)), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def simulate(n_per_level, seed, dim="colour", p=None):
    """An observer that IS the model. Returns (xs in stimulus units, rts, corrects, truth in stimulus units)."""
    p = p or dict(mu=0.2, s=0.6, psi=0.25, b0=-0.9, slope=0.8, mid=1.6, L=3.6)
    scale = 10.0 if dim == "colour" else 1.0
    rng = np.random.default_rng(seed)
    xs = np.repeat(np.array(LEVELS[dim]), n_per_level)
    u = xs / scale
    d = p["b0"] + 0.5 * p["L"] / (1 + np.exp(-p["slope"] * (u - p["mid"])))
    t1, t2 = p["psi"] + np.exp(rng.normal(p["mu"] - d, p["s"])), p["psi"] + np.exp(rng.normal(p["mu"] + d, p["s"]))
    rt, correct = np.minimum(t1, t2), (t1 < t2).astype(int)
    keep = (rt >= 0.15) & (rt <= 3.0)
    frac = -p["b0"] / (0.5 * p["L"])
    truth = dict(low=scale * (p["mid"] + np.log(frac / (1 - frac)) / p["slope"]), high=scale * (p["mid"] + np.log(9.0) / p["slope"]))
    return [float(v) for v in xs[keep]], [float(v) for v in rt[keep]], [int(v) for v in correct[keep]], truth


def test_the_module_in_the_repository_is_the_one_its_checksum_names_and_needs_nothing_else():
    wasm = open(os.path.join(WASM_DIR, "sft_fit.wasm"), "rb").read()
    assert open(os.path.join(WASM_DIR, "sft_fit.wasm.sha256"), encoding="utf-8").read().split() == [hashlib.sha256(wasm).hexdigest(), "sft_fit.wasm"]
    code = ("const m=new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));"
            "console.log(JSON.stringify([WebAssembly.Module.imports(m).map(i=>i.module+'.'+i.name).sort(),WebAssembly.Module.exports(m).map(e=>e.name).sort()]))")
    imports, exports = json.loads(subprocess.run(["node", "-e", code, os.path.join(WASM_DIR, "sft_fit.wasm")], capture_output=True, text=True, check=True).stdout)
    assert imports == ["wasi_snapshot_preview1." + n for n in ("environ_get", "environ_sizes_get", "fd_write", "proc_exit")]
    assert set(exports) >= {"memory", "sft_alloc", "sft_free", "sft_fit", "sft_logp", "sft_draws_ptr", "sft_draws_len"}
    js = open(os.path.join(WASM_DIR, "sft_fit.js"), encoding="utf-8").read()
    for name in ("environ_get", "environ_sizes_get", "fd_write", "proc_exit"):
        assert name + ":" in js, name


def test_the_defaults_are_the_labs_settings():
    """sft_fit.js carries its own copy of four lab constants; this is the check that the copies are current."""
    import fit_sft_calib as F
    from adaptive_vawm_EN import AUDIO_SHIFT, CALIB_BIAS, CALIB_LINK, CALIB_PLATEAU, LEVELS_AUDIO, LEVELS_COLOUR, to_model_units
    kw = F.lab_header()["FIT_KW"]
    js = open(os.path.join(WASM_DIR, "sft_fit.js"), encoding="utf-8").read()
    assert f'const DEFAULTS = {{ tune: {kw["tune"]}, draws: {kw["draws"]}, chains: {kw["chains"]}, target_accept: {kw["target_accept"]}, plateau: {CALIB_PLATEAU}, seed: 42 }};' in js
    assert kw["nuts_sampler"] == "nutpie" and (CALIB_LINK, CALIB_BIAS) == ("ogival", True)          # the model src/lib.rs writes out
    assert to_model_units("colour", 20.0) == 2.0 and to_model_units("audio", 1.5) == 1.5 + AUDIO_SHIFT == 1.5
    assert "colour: { scale: 10.0, shift: 0.0 }, audio: { scale: 1.0, shift: 0.0 }" in js
    assert LEVELS == dict(colour=LEVELS_COLOUR, audio=LEVELS_AUDIO)
    toml = open(os.path.join(WASM_DIR, "Cargo.toml"), encoding="utf-8").read()
    assert 'nuts-rs = { version = "0.19.1", default-features = false }' in toml


def test_log_density_is_the_models_to_rounding():
    """Against the formula written out with scipy (norm.logsf for the survival): 40 random unconstrained points per data
    set, far outside the posterior as well. PyMC's own value is NOT the reference: it loses digits in the tail."""
    from sft_fit_compare import reference_logp
    rng = np.random.default_rng(5)
    for dim, seed in (("colour", 1), ("audio", 2)):
        xs, rts, cs, _ = simulate(5, seed, dim)
        u = [x / (10.0 if dim == "colour" else 1.0) for x in xs]
        centre = np.array([1.0, np.log(0.5), np.log(0.3 / 0.7), 0.0, float(np.mean(u)), np.log(10.0), -0.5])
        pts = [centre] + [centre + rng.uniform(-1.5, 1.5, size=7) for _ in range(39)]
        res = node([dict(fn="logp", args=[u, rts, [float(c) for c in cs], [float(v) for v in th]]) for th in pts])
        for th, r in zip(pts, res):
            ref = reference_logp(u, rts, cs, th)
            assert abs(float(r["logp"]) - ref) <= 1e-11 * (1 + abs(ref)), (dim, th, r["logp"], ref)
            # the gradient: against central differences of the reference
            for j in range(7):
                up, dn = th.copy(), th.copy()
                up[j] += 1e-6; dn[j] -= 1e-6
                num = (reference_logp(u, rts, cs, up) - reference_logp(u, rts, cs, dn)) / 2e-6
                assert abs(float(r["grad"][j]) - num) <= 2e-5 * (1 + abs(num)), (dim, j, r["grad"][j], num)


def test_same_seed_same_numbers_and_a_simulated_observer_is_recovered():
    xs, rts, cs, truth = simulate(100, 3)                                     # 600 trials: the points are well determined
    a = dict(xs=xs, rts=rts, corrects=cs, dim="colour", levels=LEVELS["colour"])
    r1, r2, r3 = node([dict(fn="fitPoints", args=dict(a, seed=11)), dict(fn="fitPoints", args=dict(a, seed=11)), dict(fn="fitPoints", args=dict(a, seed=12))])
    strip = lambda r: {k: v for k, v in r.items() if k != "extra"} | {"extra": {k: v for k, v in r["extra"].items() if k != "fit_seconds"}}   # noqa: E731
    assert strip(r1) == strip(r2)                                             # deterministic
    assert r1["low"] != r3["low"] and abs(r1["low"] - r3["low"]) < 0.3 and abs(r1["high"] - r3["high"]) < 1.5
    assert abs(r1["low"] - truth["low"]) < 1.5 and abs(r1["high"] - truth["high"]) < 5.0, (r1["low"], r1["high"], truth)
    assert r1["in_range"] is True and r1["warnings"] == [] and r1["extra"]["rhat_max"] < 1.05 and r1["extra"]["n_used"] == len(xs)
    lo, hi = r1["extra"]["x50_ci90"]
    assert lo < truth["low"] < hi


def test_node_and_chromium_give_the_same_bits():
    if subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("Playwright is not installed: the browser cannot be run here")
    xs, rts, cs, _ = simulate(5, 4)
    a = dict(xs=xs, rts=rts, corrects=cs, dim="colour", levels=LEVELS["colour"], seed=42)
    n = node([dict(fn="fitPoints", args=a)])[0]
    r = subprocess.run(["node", os.path.join(ROOT, "online", "sft_fit_browser_test.js")], input=json.dumps(a), capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stderr
    b = json.loads(r.stdout)
    drop = ("fit_seconds", "load_ms", "user_agent")
    strip = lambda res: {k: v for k, v in res.items() if k != "extra"} | {"extra": {k: v for k, v in res["extra"].items() if k not in drop}}   # noqa: E731
    assert strip(n) == strip(b)
    assert b["extra"]["fit_seconds"] < 30


def summary(**kw):
    base = dict(x50_median=1.9, x50_q05=1.1, x50_q95=2.9, x50_unsolved=0.001, plateau_median=4.2, plateau_q05=2.2, plateau_q95=13.0, plateau_unsolved=0.0,
                b0=-0.9, slope=0.74, midpoint=1.39, A=1.72, varZ=0.55, divergences=3, frac_b0_ge0=0.01, frac_never_50=0.0)
    return dict(base, **kw)


@pytest.mark.parametrize("dim, s", [
    ("colour", summary()),                                                                  # both points inside the tested levels
    ("colour", summary(x50_median=float("nan"), x50_q05=float("nan"), x50_q95=float("nan"), x50_unsolved=1.0, frac_b0_ge0=0.97)),   # no 50 % point at all
    ("colour", summary(plateau_median=float("nan"), plateau_q05=float("nan"), plateau_q95=float("nan"), plateau_unsolved=1.0)),     # no plateau
    ("colour", summary(x50_median=0.3, plateau_median=9.5, x50_unsolved=0.2)),               # both outside: clipped
    ("colour", summary(x50_median=6.5, plateau_median=5.0)),                                 # reversed
    ("colour", summary(x50_median=9.0, plateau_median=12.0, frac_never_50=0.8, x50_unsolved=0.8)),   # L above the top level: H is pushed to the top
    ("audio", summary(x50_median=-2.66, plateau_median=2.02, x50_unsolved=0.537, frac_b0_ge0=0.54)),  # EN01's sound block
    ("audio", summary(x50_median=1.7, plateau_median=3.3)),
])
def test_the_rules_for_the_levels_are_the_labs_lines(dim, s, monkeypatch):
    """adaptive_vawm_EN.fit_points with its fit replaced by these numbers, against sft_fit.js pointsFromSummary."""
    pytest.importorskip("pymc")
    import adaptive_vawm_EN as A
    A.load_full_package()
    import adaptivesft.models_v2 as M2
    import adaptivesft.salience as S

    class Fake:
        posterior = {"varZ": type("V", (), {"values": np.array([s["varZ"]])})()}
        sample_stats = {"diverging": np.array([s["divergences"]])}

    def find_points(trace, plateau=0.9):
        warnings = []
        if s["frac_b0_ge0"] > 0.5:
            warnings.append("low: 多數 draw 的 b0 ≥ 0 —— 強度 0 就偏答「不一樣」，50% 點在最低層級以下")
        elif s["frac_never_50"] > 0.5:
            warnings.append("low: 多數 draw 的 −b0 ≥ A —— 曲線到頂也不到 50%")
        def pack(name, key):                               # 1000 stand-in draws: the solvable share at the median, the rest without a solution
            n_ok = int(round(1000 * (1 - s[f"{key}_unsolved"])))
            return S._pack(name, 0.0, np.concatenate([np.full(n_ok, s[f"{key}_median"]), np.full(1000 - n_ok, np.nan)]), warnings)

        high, low = pack("high", "plateau"), pack("low", "x50")
        for d, key in ((high, "plateau"), (low, "x50")):                                     # the quantiles are the summary's, not this stand-in's
            d["ci90"] = (s[f"{key}_q05"], s[f"{key}_q95"]); d["dropped"] = s[f"{key}_unsolved"]
        return {"high": high, "low": low, "warnings": warnings, "rule": f"points(x50, plateau{plateau:g})",
                "params": {k: s[k] for k in ("b0", "slope", "midpoint", "A")}}

    monkeypatch.setattr(A, "load_full_package", lambda: None)       # fit_points calls it again, which would load fresh modules over the stand-ins
    monkeypatch.setattr(M2, "fit_lnrm_v2", lambda *a, **k: Fake())
    monkeypatch.setattr(S, "find_points", find_points)
    xs = [8.0, 14.0, 20.0] if dim == "colour" else [0.4, 0.9, 1.5]
    py = A.fit_points(xs, [0.5, 0.6, 0.7], [1, 0, 1], dim, LEVELS[dim], {})
    js = node([dict(fn="pointsFromSummary", args=[{k: ("NaN" if isinstance(v, float) and np.isnan(v) else v) for k, v in s.items()}, dim, LEVELS[dim], 3])])[0]
    num = lambda v: float(v) if not isinstance(v, (list, tuple)) else [float(u) for u in v]   # noqa: E731   ("NaN" strings come back from node)
    assert (js["in_range"], js["warnings"]) == (py["in_range"], py["warnings"])
    assert num(js["low"]) == pytest.approx(py["low"], rel=1e-12) and num(js["high"]) == pytest.approx(py["high"], rel=1e-12)
    for k in ("method", "rule", "n_used", "divergences"):
        assert js["extra"][k] == py["extra"][k], k
    for k in ("x50_median", "plateau_median", "x50_ci90", "plateau_ci90", "x50_unsolved", "plateau_unsolved", "varZ"):
        assert np.allclose(num(js["extra"][k]), py["extra"][k], rtol=1e-12, equal_nan=True), k
    assert js["extra"]["params"] == py["extra"]["params"]


def test_pymc_on_the_same_trials_gives_the_same_levels():
    """The lab's fit (PyMC + nutpie, the lab's settings) and the module, two seeds each, on a simulated calibration block
    and on a larger one. The two engines must differ by no more than seeds do: here, less than 1.5 dE on L and 4 on H
    for 30 trials (the posterior's 90 % interval for H is tens of dE wide), and less for 240 trials."""
    pytest.importorskip("pymc")
    pytest.importorskip("nutpie")
    import fit_sft_calib as F
    from adaptive_vawm_EN import fit_points
    kw = F.lab_header()["FIT_KW"]
    for n_per_level, tol_low, tol_high in ((5, 1.5, 4.0), (40, 0.6, 2.0)):
        xs, rts, cs, _ = simulate(n_per_level, 6)
        py = [fit_points(xs, rts, cs, "colour", LEVELS["colour"], dict(kw, random_seed=s)) for s in (1, 2)]
        wa = node([dict(fn="fitPoints", args=dict(xs=xs, rts=rts, corrects=cs, dim="colour", levels=LEVELS["colour"], seed=s)) for s in (1, 2)])
        m = lambda rows, k: float(np.mean([float(r["extra"][k]) for r in rows]))             # noqa: E731
        assert abs(m(py, "x50_median") - m(wa, "x50_median")) < tol_low, (n_per_level, [r["extra"]["x50_median"] for r in py + wa])
        assert abs(m(py, "plateau_median") - m(wa, "plateau_median")) < tol_high, (n_per_level, [r["extra"]["plateau_median"] for r in py + wa])
        for k in ("b0", "slope", "midpoint", "A"):
            a, b = np.mean([r["extra"]["params"][k] for r in py]), np.mean([r["extra"]["params"][k] for r in wa])
            assert abs(a - b) < 0.12 * (1 + abs(a)), (n_per_level, k, a, b)


def test_the_committed_modules_are_what_the_sources_build():
    """Rebuilds both modules and compares bytes. Skipped where the Rust toolchain or its WebAssembly targets are missing."""
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True).stdout.split()
    if not {"wasm32-unknown-unknown", "wasm32-wasip1"} <= set(targets):
        pytest.skip("the WebAssembly targets are not installed (rustup target add wasm32-unknown-unknown wasm32-wasip1)")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "online", "build_wasm.py"), "--check"], capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout + r.stderr
