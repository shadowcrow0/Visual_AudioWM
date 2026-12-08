"""Convert a data file of the online SFT calibration stage (online/sft_calib/) into the lab's calibration format.

    python online/pavlovia_to_sft_calib_csv.py <file>.csv --id CODE [--force]

Writes data/<CODE>_simple_calib_trials.csv with the columns SFT_WM_nochange_EN.py writes (dim, trial, is_match,
x_planned, x, other, probe_col, probe_snd, key, rt, correct, snd_snr_db, snd_seed_s1, snd_seed_s2, snd_seed_probe)
plus `row` (the row of the online plan: it fixes the files and noise seeds) and prints a summary. Only the calibration
trials go into the file, as in the lab; the warm-up is summarised on the screen. rt is converted from ms to s.

--id is required: the page gives every session a generated id (P<date>_<time>) and the participant code is assigned
here. The noise seeds are taken from the plan (online/sft_calib/conditions.json) by row and checked against the data.
An existing output with different content is not replaced unless --force is given.

If the session has the double-factorial sets (plan version 3: the nine colour x sound pairings), they are written to
data/<CODE>_simple_main_online.csv with the columns of the lab's _simple_main.csv.

Then:  python online/fit_sft_calib.py --id CODE      (the lab's model fit, offline)
"""
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COLS = ["dim", "trial", "is_match", "x_planned", "x", "other", "probe_col", "probe_snd", "key", "rt", "correct",
        "snd_snr_db", "snd_seed_s1", "snd_seed_s2", "snd_seed_probe", "row"]
# part 3 (the double-factorial sets): the columns of the lab's data/<id>_simple_main.csv (SFT_WM_nochange_EN.py:436-442), then the online-only ones
SET_KEYS = ["color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L", "audio1_target_file", "audio1_H_file", "audio1_L_file",
            "audio2_target_file", "audio2_H_file", "audio2_L_file"]
MAIN_COLS = (["participant", "block", "set", "probe", "condition", "cond_name", "targetCol", "targetAud", "correct", "ResponseBox.keys", "ResponseBox.rt",
              "snd_seed_probe"] + SET_KEYS + ["snd_seed_s1", "snd_seed_s2", "snd_snr_db", "plan_probe", "col_level", "snd_level", "levels"])


def convert_main(path, pid, plan, force=False):
    """The double-factorial sets of a session -> data/<CODE>_simple_main_online.csv, or None if the session has none.
    `_online` in the name because the H / L levels are the lab's provisional ones, not this participant's calibrated ones:
    the file has the lab's columns but must not be pooled with lab sessions."""
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("task") == "sft_dfp"]
    if not rows:
        return None
    sets = {(st["block"], st["set"]): st for st in plan["dfp"]["sets"]}
    lv = plan["dfp"]["levels"]
    levels = f"dE H/L {lv['de_h']:g}/{lv['de_l']:g}; d' H/L {lv['dp_h']:g}/{lv['dp_l']:g} (provisional)"
    out, bad = [], 0
    for r in rows:
        st = sets.get((int(r["block"]), int(r["set"])))
        q = None if st is None else next((x for x in st["probes"] if x["probe"] == int(r["plan_probe"])), None)
        if (q is None or any(r[k] != st[k] for k in SET_KEYS) or (r["targetCol"], r["targetAud"], r["snd_seed_probe"]) != (q["targetCol"], q["targetAud"], q["snd_seed_probe"])
                or (r["snd_seed_s1"], r["snd_seed_s2"]) != (st["snd_seed_s1"], st["snd_seed_s2"])):
            bad += 1
            continue
        rt, key, corr = val(r["rt"]), val(r["key"]), val(r["correct"])
        row = dict(participant=pid, block=int(r["block"]), set=int(r["set"]), probe=int(r["probe"]), condition=int(r["condition"]), cond_name=r["cond_name"],
                   targetCol=r["targetCol"], targetAud=r["targetAud"], correct=None if corr is None else int(float(corr)),
                   snd_seed_probe=r["snd_seed_probe"], snd_seed_s1=r["snd_seed_s1"], snd_seed_s2=r["snd_seed_s2"], snd_snr_db=float(r["snr_db"]),
                   plan_probe=int(r["plan_probe"]), col_level=q["col_level"], snd_level=q["snd_level"], levels=levels)
        row["ResponseBox.keys"] = key
        row["ResponseBox.rt"] = None if rt is None else float(rt) / 1000.0
        row.update({k: r[k] for k in SET_KEYS})
        out.append(row)
    if bad:
        raise SystemExit(f"{path}: {bad} double-factorial probes do not match online/sft_calib/conditions.json (another version of the plan?).")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=MAIN_COLS)
    w.writeheader()
    w.writerows(out)
    dst = os.path.join(ROOT, "data", f"{pid}_simple_main_online.csv")
    if os.path.exists(dst) and not force and open(dst, encoding="utf-8", newline="").read() != buf.getvalue():
        raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists with different content. Use another --id, or --force to replace it.")
    with open(dst, "w", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue())
    main = [r for r in out if r["block"] > 0]
    print(f"  double-factorial part ({levels}): {len(out) - len(main)} practice + {len(main)} probes -> {os.path.relpath(dst, ROOT)}")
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
    if rows[0].get("design") != "sft_calib":
        raise SystemExit(f"{path}: design is {rows[0].get('design')!r}, not 'sft_calib'")
    whole_plan = json.load(open(os.path.join(HERE, "sft_calib", "conditions.json"), encoding="utf-8"))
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
                        row=int(r["row"])))
    if bad_seed:
        raise SystemExit(f"{path}: {bad_seed} trials do not match online/sft_calib/conditions.json (another version of the plan?). "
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
    print(f"{pid} (page id {first['participant']}, order seed {first['order_seed']}, {first['snr_db']} dB): "
          f"{len(out)} calibration trials -> {os.path.relpath(dst, ROOT)}")
    for dim in ("colour", "audio"):
        warm = [r for r in rows if r["dim"] == dim and r["phase"] == "warmup"]
        wc = [int(float(r["correct"])) for r in warm if val(r["correct"]) is not None]
        cal = [r for r in out if r["dim"] == dim]
        use = [r for r in cal if r["other"] == "T" and not r["is_match"] and r["key"] is not None]
        same = [r for r in cal if r["other"] == "T" and r["is_match"] and r["key"] is not None]
        levels = sorted({r["x_planned"] for r in use})
        hits = "  ".join(f"{lv:g}: {sum(r['correct'] for r in use if r['x_planned'] == lv)}/{sum(1 for r in use if r['x_planned'] == lv)}" for lv in levels)
        print(f"  {dim:6s} warm-up {sum(wc)}/{len(warm)} correct | calibration: no response {sum(r['key'] is None for r in cal)}/{len(cal)}, "
              f"false alarms {sum(r['key'] == 'n' for r in same)}/{len(same)} | 'different' correct by planned level  {hits}")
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
