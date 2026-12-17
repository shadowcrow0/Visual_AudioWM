"""Fit the SFT calibration model to converted calibration trials, offline: the step the lab session does on the spot.

    python online/fit_sft_calib.py --id CODE [--quick] [--out PATH] [--force]

Reads data/<CODE>_simple_calib_trials.csv (online/pavlovia_to_sft_calib_csv.py, or a lab session's file) and writes
data/<CODE>_simple_calib.json in the lab's format: per dimension the low level (50 % point) and the high level (plateau),
whether they fell inside the tested range, the false-alarm rate, how many trials were used, and the fit's warnings.

It runs the SAME selection and the SAME fit as SFT_WM_nochange_EN.py:349-361 (calibrate): trials whose other dimension
is the target, that are not matches, that have a response, with RT_MIN <= rt <= RT_MAX; adaptive_vawm_EN.fit_points
with the lab's FIT_KW. The lab script cannot be imported (it opens a window), so RT_MIN / RT_MAX / FIT_KW are read from
its header. --quick uses the lab's QUICK settings (300 / 300 draws, 2 chains): for checking that the pipeline runs,
not for results. An existing result file is never replaced unless --force is given; --out writes somewhere else.

Checked against a lab session (EN01, 2026-11-24): same 29 / 30 trials selected and the same false-alarm rates as the
session's own file, and colour L 18.6 / H 41.5 against L 18.7 / H 41.7 from the earlier refit with this model
(review/pilot_2026-11-24_EN01_s002.md).

Needs PyMC and the adaptiveSFT package next to this repository (as the lab machine has).
"""
import ast
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from adaptive_vawm_EN import CALIB_BIAS, CALIB_LINK, CALIB_PLATEAU, LEVELS_AUDIO, LEVELS_COLOUR, fit_points, load_full_package  # noqa: E402

LAB_SCRIPT = os.path.join(ROOT, "SFT_WM_nochange_EN.py")


def lab_header():
    """RT_MIN, RT_MAX and the two FIT_KW of the lab script (the first is the real one, the second the QUICK one)."""
    out, fit = {}, []
    tree = ast.parse(open(LAB_SCRIPT, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            tgt = node.targets[0]
            names = [tgt.id] if isinstance(tgt, ast.Name) else [e.id for e in getattr(tgt, "elts", []) if isinstance(e, ast.Name)]
            if names == ["FIT_KW"]:
                fit.append(eval(compile(ast.Expression(node.value), LAB_SCRIPT, "eval"), {"__builtins__": {}, "dict": dict}))
            elif names == ["RT_MIN", "RT_MAX"] and "RT_MIN" not in out:
                out["RT_MIN"], out["RT_MAX"] = eval(compile(ast.Expression(node.value), LAB_SCRIPT, "eval"), {"__builtins__": {}})
    if len(fit) != 2 or "RT_MIN" not in out:
        raise SystemExit(f"{LAB_SCRIPT}: could not read RT_MIN / RT_MAX / FIT_KW")
    out["FIT_KW"], out["FIT_KW_QUICK"] = fit
    return out


def num(v):
    return None if v in (None, "") else float(v)


def fit_dim(rows, dim, K, fit_kw):
    levels = LEVELS_COLOUR if dim == "colour" else LEVELS_AUDIO
    # `void`: only in online sessions since plan version 6 (full screen or zoom lost during the trial); the page's own fit skips them too
    rows = [r for r in rows if not r.get("void")]
    use = [r for r in rows if r["dim"] == dim and r["other"] == "T" and not r["is_match"] and r["key"] is not None
           and K["RT_MIN"] <= r["rt"] <= K["RT_MAX"]]
    t0 = time.time()
    res = fit_points([r["x"] for r in use], [r["rt"] for r in use], [r["correct"] for r in use], dim, levels, fit_kw)
    aa = [r["key"] == "n" for r in rows if r["dim"] == dim and r["other"] == "T" and r["is_match"] and r["key"] is not None]
    out = dict(dim=dim, high=float(res["high"]), low=float(res["low"]), in_range=res["in_range"],
               false_alarm=float(np.mean(aa)) if aa else None, n_used=len(use), fit_seconds=round(time.time() - t0),
               warnings=list(res["warnings"]), extra=dict(res["extra"]))
    if dim == "audio":
        out["extra"]["dprime_high"] = float(res["high"])
        out["extra"]["dprime_low"] = float(res["low"])
    return out


if __name__ == "__main__":
    if "--id" not in sys.argv:
        raise SystemExit(__doc__)
    pid = sys.argv[sys.argv.index("--id") + 1]
    quick = "--quick" in sys.argv
    K = lab_header()
    src = os.path.join(ROOT, "data", f"{pid}_simple_calib_trials.csv")
    rows = []
    with open(src, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(dict(dim=r["dim"], other=r["other"], is_match=int(r["is_match"]), key=r["key"] or None, x=float(r["x"]),
                             rt=num(r["rt"]), correct=None if r["correct"] == "" else int(float(r["correct"])), void=r.get("void") or ""))
    load_full_package()                                # the full adaptivesft package: the lnrm fit needs PyMC
    fit_kw = K["FIT_KW_QUICK"] if quick else K["FIT_KW"]
    calib = dict(info=dict(participant=pid, method=f"lnrm_{CALIB_LINK}{'+b0' if CALIB_BIAS else ''}",
                           rule=f"L = 50 % point, H = plateau {CALIB_PLATEAU:g} (DECISIONS 25)", fitted="offline, online/fit_sft_calib.py" + (" --quick" if quick else ""),
                           fit_kw={k: v for k, v in fit_kw.items()}))
    for dim in ("colour", "audio"):
        if any(r["dim"] == dim for r in rows):
            calib[dim] = fit_dim(rows, dim, K, fit_kw)
            o = calib[dim]
            print(f"[{dim}] H={o['high']:.2f} L={o['low']:.2f} in_range={o['in_range']} FA={o['false_alarm']} n={o['n_used']} fit {o['fit_seconds']}s {o['warnings']}")
    dst = (sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv
           else os.path.join(ROOT, "data", f"{pid}_simple_calib.json" if not quick else f"{pid}_simple_calib_quick.json"))
    # A lab session already has this file, written during the session, possibly by an older model. It is the record of what
    # that session actually used; a refit must not replace it by accident (it did once, on 2026-12-06, and was restored).
    if os.path.exists(dst) and "--force" not in sys.argv:
        raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists and was not replaced. Write the refit elsewhere with --out PATH, or add --force.")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print("wrote", os.path.relpath(dst, ROOT))
