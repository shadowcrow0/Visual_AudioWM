"""Convert a data file of the online SFT pages into the lab's formats. Both projects are read (DECISIONS 42):
online/sft_calib/ (the adaptive procedure only) and online/sft_main/ (the same, then the main task). The file's
`design` column says which one it is, and the plan of THAT project (its conditions.json) is the one it is checked against.

    python online/pavlovia_to_sft_calib_csv.py <file>.csv --id CODE [--force]

Writes data/<CODE>_simple_calib_trials.csv with the columns SFT_WM_nochange_EN.py writes (dim, trial, is_match,
x_planned, x, other, probe_col, probe_snd, key, rt, correct, snd_snr_db, snd_seed_s1, snd_seed_s2, snd_seed_probe)
plus `row` (the row of the online plan: it fixes the files and noise seeds) and prints a summary. Only the calibration
trials go into the file, as in the lab; the warm-up is summarised on the screen. rt is converted from ms to s.

--id is required: the page gives every session a generated id (P<date>_<time>) and the participant code is assigned
here. The noise seeds are taken from the plan (online/<design>/conditions.json) by row and checked against the data.
An existing output with different content is not replaced unless --force is given.

If the session has the double-factorial sets (the project sft_main; before the split, sft_calib from plan version 3:
the nine colour x sound pairings), they are written to data/<CODE>_simple_main_online.csv with the columns of the lab's
_simple_main.csv.

Since plan version 5 the page fits the calibration model itself (WebAssembly) and runs the double-factorial sets at the
participant's own H and L. The two fits are written to data/<CODE>_simple_calib_browser.json in the layout of the lab's
<id>_simple_calib.json, and every double-factorial row is checked: its stimuli must be the ones the plan gives for the
levels the row names.

Then:  python online/fit_sft_calib.py --id CODE      (the lab's PyMC fit, offline: writes <CODE>_simple_calib.json, to
                                                      compare with what the browser computed)
"""
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DESIGNS = ("sft_calib", "sft_main")      # the two projects: one page program, two plans
COLS = ["dim", "trial", "is_match", "x_planned", "x", "other", "probe_col", "probe_snd", "key", "rt", "correct",
        "snd_snr_db", "snd_seed_s1", "snd_seed_s2", "snd_seed_probe", "row",
        "void"]       # plan version 6: "" or what was lost during the trial ("fullscreen" / "zoom"); a void trial is not used by the fit (online/fit_sft_calib.py skips it too)
# part 3 (the double-factorial sets): the columns of the lab's data/<id>_simple_main.csv (SFT_WM_nochange_EN.py:436-442), then the online-only ones
SET_KEYS = ["color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L", "audio1_target_file", "audio1_H_file", "audio1_L_file",
            "audio2_target_file", "audio2_H_file", "audio2_L_file"]
MAIN_COLS = (["participant", "block", "set", "probe", "condition", "cond_name", "targetCol", "targetAud", "correct", "ResponseBox.keys", "ResponseBox.rt",
              "snd_seed_probe"] + SET_KEYS + ["snd_seed_s1", "snd_seed_s2", "snd_snr_db", "plan_probe", "col_level", "snd_level", "levels",
                                              # plan version 5: the levels asked for, where they came from, and the difference this probe actually showed
                                              "dfp_de_h", "dfp_de_l", "dfp_dp_h", "dfp_dp_l", "levels_source", "col_de", "snd_dprime", "probe_file",
                                              # plan version 6: "" or what was lost during the probe or its set's study ("fullscreen" / "zoom"); void_study = 1 when it was the study
                                              "void", "void_study"])


def nearest(values, x):
    """Index of the value nearest to x, the first one on a tie (np.argmin; the page's `nearest` is the same rule)."""
    best = 0
    for i in range(1, len(values)):
        if abs(values[i] - x) < abs(values[best] - x):
            best = i
    return best


def resolve_set(st, grid, lv):
    """The twelve stimuli of a set for one participant's levels lv = dict(de_h, de_l, dp_h, dp_l): what the page's
    resolveSet computes and what make_study_set gives in the lab (SFT_WM_nochange_EN.py:373). Colour: the entry of the
    set's table nearest to the level. Sound: the foil consonant whose d' is nearest to the level. Returns the lab's
    keys, plus the difference actually shown for each foil (color1_H_de ..., audio1_H_dprime ..., audio1_H_foil ...)."""
    out = {k: st[k] for k in ("color1_target", "color2_target", "audio1_target_file", "audio2_target_file")}
    for i in (1, 2):
        for lev, de, dp in (("H", lv["de_h"], lv["dp_h"]), ("L", lv["de_l"], lv["dp_l"])):
            j = nearest(grid, de)
            out[f"color{i}_{lev}"], out[f"color{i}_{lev}_de"] = st[f"color{i}_grid"][j], st[f"color{i}_grid_de"][j]
            foil, d, token = st[f"audio{i}_foils"][nearest([f[1] for f in st[f"audio{i}_foils"]], dp)]
            out[f"audio{i}_{lev}_file"], out[f"audio{i}_{lev}_dprime"], out[f"audio{i}_{lev}_foil"] = token, d, foil
    return out


def convert_fits(path, pid, force=False):
    """The fits the page ran (task = sft_fit) -> data/<CODE>_simple_calib_browser.json in the layout of the lab's
    <id>_simple_calib.json. None for a session without them (plan versions 1-4, or one that ended before the first fit)."""
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("task") == "sft_fit"]
    if not rows:
        return None
    calib = dict(info=dict(participant=pid, fitted=f"in the browser, online/{rows[0].get('design')} (WebAssembly)", design=rows[0].get("design"), page_id=rows[0].get("participant"), plan_version=val(rows[0].get("version")),
                           # what the participant said and what the page could see of the display (DECISIONS 42)
                           screening={k: val(rows[0].get(k)) for k in ("native_english", "wired_headphones", "night_light_off")},
                           display={k: val(rows[0].get(k)) for k in ("local_hour", "tz_offset_min", "forced_colors", "inverted_colors", "prefers_dark", "color_gamut", "style_changed",
                                                                     "screen_w", "screen_h", "dpr_start", "fs_gate_ms")},
                           # plan version 6: where the participant came from (empty when the link had no Prolific parameters)
                           prolific={k: val(rows[0].get(k)) for k in ("prolific_pid", "prolific_study_id", "prolific_session_id")}))
    for r in rows:
        extra = json.loads(r["extra"])
        fa = val(r["false_alarm"])
        d = dict(dim=r["dim"], high=float(r["high"]), low=float(r["low"]), in_range=None if val(r["in_range"]) is None else bool(int(float(r["in_range"]))),
                 false_alarm=None if fa is None else float(fa), n_used=int(float(r["n_used"])), n_void=int(float(val(r.get("n_void")) or 0)), fit_seconds=round(float(r["fit_ms"]) / 1000.0, 2),
                 warnings=json.loads(r["warnings"]), source=r["source"], extra=extra)
        if r["dim"] == "audio":
            d["extra"]["dprime_high"], d["extra"]["dprime_low"] = d["high"], d["low"]
        calib[r["dim"]] = d
        print(f"  fit in the browser [{r['dim']}]: H={d['high']:.2f} L={d['low']:.2f} in_range={d['in_range']} FA={d['false_alarm']} n={d['n_used']} "
              f"{d['fit_seconds']} s ({d['source']})" + (f"  rhat {extra['rhat_max']:.3f}, {extra['divergences']:g} divergences" if "rhat_max" in extra else "")
              + ("  " + "; ".join(d["warnings"]) if d["warnings"] else ""))
    text = json.dumps(calib, ensure_ascii=False, indent=2)
    dst = os.path.join(ROOT, "data", f"{pid}_simple_calib_browser.json")
    if os.path.exists(dst) and not force and open(dst, encoding="utf-8").read() != text:
        raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists with different content. Use another --id, or --force to replace it.")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    return dst


def convert_main(path, pid, plan, force=False):
    """The double-factorial sets of a session -> data/<CODE>_simple_main_online.csv, or None if the session has none.
    `_online` in the name: the file has the lab's columns but the colours are uncalibrated and the sets are few, so it
    must not be pooled with lab sessions. Since plan version 5 H and L are the participant's own (fitted on the page)."""
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("task") == "sft_dfp"]
    if not rows:
        return None
    if "dfp" not in plan:
        raise SystemExit(f"{path}: the file has main-task rows, but the plan of {plan['design']} has no main task.")
    sets = {(st["block"], st["set"]): st for st in plan["dfp"]["sets"]}
    grid = plan["dfp"]["de_grid"]
    out, bad, levels = [], 0, ""
    for r in rows:
        st = sets.get((int(r["block"]), int(r["set"])))
        q = None if st is None else next((x for x in st["probes"] if x["probe"] == int(r["plan_probe"])), None)
        ok = q is not None
        if ok:
            # the stimuli the plan gives for the levels this row names: the row must show exactly those
            lv = dict(de_h=float(r["dfp_de_h"]), de_l=float(r["dfp_de_l"]), dp_h=float(r["dfp_dp_h"]), dp_l=float(r["dfp_dp_l"]))
            R = resolve_set(st, grid, lv)
            i = q["snd_key"][5]
            file = q["file"] if q["snd_level"] == "A" else q["files"][R[f"audio{i}_{q['snd_level']}_foil"]]
            ok = (all(r[k] == R[k] for k in SET_KEYS) and (r["targetCol"], r["targetAud"], r["probe_file"]) == (R[q["col_key"]], R[q["snd_key"]], file)
                  and (r["snd_seed_probe"], r["snd_seed_s1"], r["snd_seed_s2"]) == (q["snd_seed_probe"], st["snd_seed_s1"], st["snd_seed_s2"])
                  and (r["col_level"], r["snd_level"], int(r["condition"])) == (q["col_level"], q["snd_level"], q["condition"]))
            levels = f"dE H/L {lv['de_h']:.4g}/{lv['de_l']:.4g}; d' H/L {lv['dp_h']:.4g}/{lv['dp_l']:.4g} ({r['levels_source']})"
        if not ok:
            bad += 1
            continue
        rt, key, corr = val(r["rt"]), val(r["key"]), val(r["correct"])
        row = dict(participant=pid, block=int(r["block"]), set=int(r["set"]), probe=int(r["probe"]), condition=int(r["condition"]), cond_name=r["cond_name"],
                   targetCol=r["targetCol"], targetAud=r["targetAud"], correct=None if corr is None else int(float(corr)),
                   snd_seed_probe=r["snd_seed_probe"], snd_seed_s1=r["snd_seed_s1"], snd_seed_s2=r["snd_seed_s2"], snd_snr_db=float(r["snr_db"]),
                   plan_probe=int(r["plan_probe"]), col_level=q["col_level"], snd_level=q["snd_level"], levels=levels,
                   dfp_de_h=lv["de_h"], dfp_de_l=lv["de_l"], dfp_dp_h=lv["dp_h"], dfp_dp_l=lv["dp_l"], levels_source=r["levels_source"],
                   col_de=float(r["col_de"]), snd_dprime=float(r["snd_dprime"]), probe_file=r["probe_file"],
                   void=val(r.get("void")) or "", void_study=int(float(val(r.get("void_study")) or 0)))
        row["ResponseBox.keys"] = key
        row["ResponseBox.rt"] = None if rt is None else float(rt) / 1000.0
        row.update({k: r[k] for k in SET_KEYS})
        out.append(row)
    if bad:
        raise SystemExit(f"{path}: {bad} double-factorial probes do not match online/{plan['design']}/conditions.json (another version of the plan?).")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=MAIN_COLS)
    w.writeheader()
    w.writerows(out)
    dst = os.path.join(ROOT, "data", f"{pid}_simple_main_online.csv")
    if os.path.exists(dst) and not force and open(dst, encoding="utf-8", newline="").read() != buf.getvalue():
        raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists with different content. Use another --id, or --force to replace it.")
    with open(dst, "w", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue())
    nvoid = sum(bool(r["void"]) for r in out)
    main = [r for r in out if r["block"] > 0 and not r["void"]]
    print(f"  double-factorial part ({levels}): {sum(r['block'] == 0 for r in out)} practice + {sum(r['block'] > 0 for r in out)} probes -> {os.path.relpath(dst, ROOT)}"
          + (f"; {nvoid} void (full screen or zoom lost), left out of the counts below" if nvoid else ""))
    pairs = [(c, s_) for c in "AHL" for s_ in "AHL"]
    cell = lambda c, s_: [r for r in main if (r["col_level"], r["snd_level"]) == (c, s_)]          # noqa: E731
    print("    correct / answered / shown per pairing, written colour-sound (A = studied, H = clearly different, L = slightly different):")
    print("      " + "   ".join(f"{c}-{s_} {sum(r['correct'] == 1 for r in cell(c, s_))}/{sum(r['correct'] is not None for r in cell(c, s_))}/{len(cell(c, s_))}" for c, s_ in pairs))
    return dst


def val(v):
    """jsPsych writes null as the string 'null' (and sometimes '') in its CSV."""
    return None if v in (None, "", "null") else v


def convert(path, pid, force=False):
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("task") == "sft_calib"]
    if not rows:
        raise SystemExit(f"{path}: no sft_calib trials")
    design = rows[0].get("design")
    if design not in DESIGNS:
        raise SystemExit(f"{path}: design is {design!r}, not one of {DESIGNS}")
    whole_plan = json.load(open(os.path.join(HERE, design, "conditions.json"), encoding="utf-8"))
    plan = {(t["phase"], t["dim"], int(t["row"])): t for t in whole_plan["trials"]}
    out, bad_seed = [], 0
    for r in rows:
        p = plan.get((r["phase"], r["dim"], int(r["row"])))
        # seeds AND files: version 2 of the plan changed the probe of four trials and kept their seeds (DECISIONS 35)
        if (p is None or (str(r["seed_s1"]), str(r["seed_s2"]), str(r["seed_probe"])) != (p["seed_s1"], p["seed_s2"], p["seed_probe"])
                or (r["snd_s1"], r["snd_s2"], r["probe_snd"]) != (p["snd_s1"], p["snd_s2"], p["probe_snd"])):
            bad_seed += 1
        if r["phase"] != "calib":
            continue
        rt, key, corr, xp = val(r["rt"]), val(r["key"]), val(r["correct"]), val(r["x_planned"])
        out.append(dict(dim=r["dim"], trial=int(r["trial"]), is_match=int(r["is_match"]), x_planned=None if xp is None else float(xp),
                        x=float(r["x"]), other=r["other"], probe_col=r["probe_col"], probe_snd=r["probe_snd"], key=key,
                        rt=None if rt is None else float(rt) / 1000.0, correct=None if corr is None else int(float(corr)),
                        snd_snr_db=float(r["snr_db"]), snd_seed_s1=r["seed_s1"], snd_seed_s2=r["seed_s2"], snd_seed_probe=r["seed_probe"],
                        row=int(r["row"]), void=val(r.get("void")) or ""))
    if bad_seed:
        raise SystemExit(f"{path}: {bad_seed} trials do not match online/{design}/conditions.json (another version of the plan?). "
                         "Convert with the conditions.json the session was run with.")
    out.sort(key=lambda r: (["colour", "audio"].index(r["dim"]), r["trial"]))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS)
    w.writeheader()
    w.writerows(out)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    dst = os.path.join(ROOT, "data", f"{pid}_simple_calib_trials.csv")
    if os.path.exists(dst) and not force and open(dst, encoding="utf-8", newline="").read() != buf.getvalue():
        raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists with different content (a lab session or an earlier online session of "
                         f"{pid}?). Use another --id, or --force to replace it.")
    with open(dst, "w", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue())

    first = rows[0]
    kind = "the per-trial file: what had been sent when the session stopped" if path.endswith("_trials.csv") else "the complete file"
    print(f"{pid} ({design}, page id {first['participant']}, order seed {first['order_seed']}, {first['snr_db']} dB; {kind}): "
          f"{len(out)} calibration trials -> {os.path.relpath(dst, ROOT)}")
    if val(first.get("prolific_pid")):
        print(f"  from Prolific: participant {first['prolific_pid']}, study {first.get('prolific_study_id')}, session {first.get('prolific_session_id')}")
    last = rows[-1]
    if val(last.get("fs_exits")) is not None:
        print(f"  full screen left {int(float(last['fs_exits']))}x, zoom seen {int(float(last['zoom_events']))}x, void calibration trials {sum(bool(r['void']) for r in out)}"
              f" | uploads before the last calibration trial: {val(last.get('save_ok')) or 0} ok, {val(last.get('save_fail')) or 0} failed")
    for dim in ("colour", "audio"):
        warm = [r for r in rows if r["dim"] == dim and r["phase"] == "warmup"]
        wc = [int(float(r["correct"])) for r in warm if val(r["correct"]) is not None]
        cal = [r for r in out if r["dim"] == dim]
        use = [r for r in cal if not r["void"] and r["other"] == "T" and not r["is_match"] and r["key"] is not None]
        same = [r for r in cal if not r["void"] and r["other"] == "T" and r["is_match"] and r["key"] is not None]
        levels = sorted({r["x_planned"] for r in use})
        hits = "  ".join(f"{lv:g}: {sum(r['correct'] for r in use if r['x_planned'] == lv)}/{sum(1 for r in use if r['x_planned'] == lv)}" for lv in levels)
        print(f"  {dim:6s} warm-up {sum(wc)}/{len(warm)} correct | calibration: no response {sum(r['key'] is None for r in cal)}/{len(cal)}, "
              f"false alarms {sum(r['key'] == 'n' for r in same)}/{len(same)} | 'different' correct by planned level  {hits}")
    convert_fits(path, pid, force)
    convert_main(path, pid, whole_plan, force)
    return dst


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--id" not in sys.argv or len(args) < 2:
        raise SystemExit(__doc__)
    pid = sys.argv[sys.argv.index("--id") + 1]
    files = [a for a in args if a != pid]
    for f in files:
        convert(f, pid, force="--force" in sys.argv)
