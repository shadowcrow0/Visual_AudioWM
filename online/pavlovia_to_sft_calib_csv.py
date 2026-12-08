"""Convert a data file of the online SFT calibration stage (online/sft_calib/) into the lab's calibration format.

    python online/pavlovia_to_sft_calib_csv.py <file>.csv --id CODE [--force]

Writes data/<CODE>_simple_calib_trials.csv with the columns SFT_WM_nochange_EN.py writes (dim, trial, is_match,
x_planned, x, other, probe_col, probe_snd, key, rt, correct, snd_snr_db, snd_seed_s1, snd_seed_s2, snd_seed_probe)
plus `row` (the row of the online plan: it fixes the files and noise seeds) and prints a summary. Only the calibration
trials go into the file, as in the lab; the warm-up is summarised on the screen. rt is converted from ms to s.

--id is required: the page gives every session a generated id (P<date>_<time>) and the participant code is assigned
here. The noise seeds are taken from the plan (online/sft_calib/conditions.json) by row and checked against the data.
An existing output with different content is not replaced unless --force is given.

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
    plan = {(t["phase"], t["dim"], int(t["row"])): t for t in
            json.load(open(os.path.join(HERE, "sft_calib", "conditions.json"), encoding="utf-8"))["trials"]}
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
    return dst


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--id" not in sys.argv or len(args) < 2:
        raise SystemExit(__doc__)
    pid = sys.argv[sys.argv.index("--id") + 1]
    files = [a for a in args if a != pid]
    for f in files:
        convert(f, pid, force="--force" in sys.argv)
