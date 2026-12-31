"""Convert a data file of the online SFT page WITH A RETRO-CUE (online/sft_retrocue/, design "sft_retrocue") into the
lab's formats. Files of online/sft_calib/ and online/sft_main/ are converted by online/pavlovia_to_sft_calib_csv.py,
which refuses this design; this script refuses theirs.

    python online/pavlovia_to_sft_retrocue_csv.py <file>.csv --id CODE [--force] [--plan <folder with conditions.json>]

Writes, with "retrocue" in every name so that nothing that reads the files of the experiment without a cue
(<CODE>_simple_*) picks them up by accident:

    data/<CODE>_retrocue_calib_trials.csv     the calibration trials (parts 1 and 2), the columns of <CODE>_simple_calib_trials.csv
    data/<CODE>_retrocue_calib_browser.json   the two fits the page ran, the layout of <CODE>_simple_calib_browser.json
    data/<CODE>_retrocue_main_online.csv      part 3: the columns of <CODE>_simple_main_online.csv, then the cue columns

The calibration and the stimuli of part 3 are checked exactly as for sft_main: the work is done by the functions of
pavlovia_to_sft_calib_csv.py (convert, convert_fits, convert_main: every part-3 row must show the stimuli the plan gives
for the levels the row names), run against this project's plan into a temporary folder. That module is used unchanged;
its three settings that name the project (DESIGNS, the folder of the plans, the output folder) are set for the length of
the call and put back. Then every part-3 row's cue columns are checked against the plan and added:

    procedure, cue_type (valid | invalid | none), cue_pair (1 | 2 | ""), cue_shape, cue_kind, cue_dur (s), snd_seed_cue,
    probed_pair, probe_form, probe_shape, probe_kind, shape1, shape2, kind1, kind2     the columns of the lab's <id>_retrocue_main.csv
    cue_file     the noise file of the cue ("" for none)
    cue_drawn    what the page found on the screen when the cue interval began: the shape, or "fixation"
    cue_ms       how long the cue interval lasted on the participant's computer

--id is required (the participant code is assigned here, never in the link). An existing output with different
content is not replaced unless --force is given. The offline PyMC fit (online/fit_sft_calib.py) reads
<CODE>_simple_calib_trials.csv: it does not find a retro-cue session's calibration file under this name.
"""
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pavlovia_to_sft_calib_csv as C  # noqa: E402

DESIGN = "sft_retrocue"
LAB_CUE_COLS = ["procedure", "cue_type", "cue_pair", "cue_shape", "cue_kind", "cue_dur", "snd_seed_cue", "probed_pair", "probe_form", "probe_shape", "probe_kind",
                "shape1", "shape2", "kind1", "kind2"]                     # as SFT_WM_retrocue_EN.py writes them
CUE_COLS = LAB_CUE_COLS + ["cue_file", "cue_drawn", "cue_ms"]            # online only
MAIN_COLS = C.MAIN_COLS + CUE_COLS
RENAME = {"_simple_calib_trials.csv": "_retrocue_calib_trials.csv", "_simple_calib_browser.json": "_retrocue_calib_browser.json",
          "_simple_main_online.csv": "_retrocue_main_online.csv"}


def base_convert(path, pid, plan_file, tmp):
    """pavlovia_to_sft_calib_csv.convert for this design: the plan is read from plan_file, the three files are written
    under tmp/data. Returns what it printed."""
    plans = os.path.join(tmp, "plans")
    os.makedirs(os.path.join(plans, DESIGN))
    shutil.copyfile(plan_file, os.path.join(plans, DESIGN, "conditions.json"))
    keep = (C.DESIGNS, C.HERE, C.ROOT)
    said = io.StringIO()
    try:
        C.DESIGNS, C.HERE, C.ROOT = (DESIGN,), plans, tmp
        with contextlib.redirect_stdout(said):
            C.convert(path, pid, force=True)
    finally:
        C.DESIGNS, C.HERE, C.ROOT = keep
    return said.getvalue()


def cue_columns(r, plan):
    """The cue columns of one part-3 row of the page's file, or None if they are not what the plan says for that probe."""
    st = next((s for s in plan["dfp"]["sets"] if (s["block"], s["set"]) == (int(r["block"]), int(r["set"]))), None)
    q = None if st is None else next((x for x in st["probes"] if x["probe"] == int(r["plan_probe"])), None)
    if q is None:
        return None
    rc = plan["retrocue"]
    pair = C.val(r["cue_pair"])
    got = dict(procedure=r["procedure"], cue_type=r["cue_type"], cue_pair="" if pair is None else int(float(pair)), cue_shape=C.val(r["cue_shape"]) or "",
               cue_kind=C.val(r["cue_kind"]) or "", cue_dur=float(r["cue_dur"]), snd_seed_cue=C.val(r["snd_seed_cue"]) or "", probed_pair=int(float(r["probed_pair"])),
               probe_form=r["probe_form"], probe_shape=r["probe_shape"], probe_kind=r["probe_kind"],
               shape1=r["shape1"], shape2=r["shape2"], kind1=r["kind1"], kind2=r["kind2"], cue_file=C.val(r["cue_file"]) or "")
    want = dict(procedure=plan["procedure"], cue_dur=float(rc["cue_dur_s"]), probe_form=rc["probe_form"],
                **{k: q[k] for k in ("cue_type", "cue_pair", "cue_shape", "cue_kind", "snd_seed_cue", "probed_pair", "probe_shape", "probe_kind", "cue_file")},
                **{k: st[k] for k in ("shape1", "shape2", "kind1", "kind2")})
    if got != want:
        return None
    ms = C.val(r.get("cue_ms"))
    got.update(cue_drawn=C.val(r.get("cue_drawn")) or "", cue_ms=None if ms is None else int(float(ms)))
    return got


def convert(path, pid, force=False, plan_dir=None):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    designs = {r.get("design") for r in rows if r.get("task") in ("sft_calib", "sft_dfp", "sft_fit")}
    if designs != {DESIGN}:
        raise SystemExit(f"{path}: design is {sorted(str(d) for d in designs)}, not {DESIGN!r} (files of sft_calib / sft_main: online/pavlovia_to_sft_calib_csv.py)")
    plan_file = os.path.join(plan_dir or os.path.join(HERE, DESIGN), "conditions.json")
    plan = json.load(open(plan_file, encoding="utf-8"))
    out_dir = os.path.join(ROOT, "data")
    texts, main = {}, None                     # every output is checked before any is written: a refused file leaves nothing behind
    with tempfile.TemporaryDirectory() as tmp:
        said = base_convert(path, pid, plan_file, tmp)
        for old, new in RENAME.items():
            src = os.path.join(tmp, "data", pid + old)
            if not os.path.exists(src):
                continue
            text = open(src, encoding="utf-8", newline="").read()
            if old == "_simple_main_online.csv":
                # the rows convert_main wrote are the file's part-3 rows in the file's order (it refuses the file if any of them does not match the plan)
                base = list(csv.DictReader(io.StringIO(text)))
                dfp = [r for r in rows if r.get("task") == "sft_dfp"]
                cues = [cue_columns(r, plan) for r in dfp]
                bad = sum(c is None for c in cues)
                if bad or len(base) != len(dfp):
                    raise SystemExit(f"{path}: the cue columns of {bad} part-3 probes do not match {os.path.relpath(plan_file, ROOT)} (another version of the plan, or the other probe form?).")
                main = [dict(b, **c) for b, c in zip(base, cues)]
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=MAIN_COLS)
                w.writeheader()
                w.writerows(main)
                text = buf.getvalue()
            texts[os.path.join(out_dir, pid + new)] = text
    for dst, text in texts.items():
        if os.path.exists(dst) and not force and open(dst, encoding="utf-8", newline="").read() != text:
            raise SystemExit(f"{os.path.relpath(dst, ROOT)} already exists with different content. Use another --id, or --force to replace it.")
    os.makedirs(out_dir, exist_ok=True)
    for dst, text in texts.items():
        with open(dst, "w", newline="", encoding="utf-8") as f:
            f.write(text)
    for old, new in RENAME.items():
        said = said.replace(old, new)
    print(said, end="")
    if main:
        use = [r for r in main if int(r["block"]) > 0 and not r["void"]]
        print(f"  retro-cue (probe form {plan['retrocue']['probe_form']!r}, cue {plan['retrocue']['cue_dur_s']:g} s); sets without feedback, void probes left out:")
        for t in ("valid", "invalid", "none"):
            c = [r for r in use if r["cue_type"] == t]
            ans = [r for r in c if r["correct"] not in ("", None)]
            rts = [float(r["ResponseBox.rt"]) for r in ans if r["ResponseBox.rt"] not in ("", None)]
            print(f"    {t:8s} {len(c):3d} probes, correct {sum(int(r['correct']) for r in ans)}/{len(ans)} answered" + (f", mean RT {sum(rts) / len(rts):.3f} s" if rts else ""))
        wrong = [r for r in main if r["cue_drawn"] != (r["cue_shape"] or "fixation")]
        ms = [r["cue_ms"] for r in main if r["cue_ms"] is not None]
        print(f"    cue interval as the page saw it: {len(main) - len(wrong)}/{len(main)} probes showed what the plan says"
              + (f"; {min(ms)}-{max(ms)} ms long" if ms else "") + (f"  WARNING: {len(wrong)} did not (cue_drawn)" if wrong else ""))
    return os.path.join(out_dir, pid + "_retrocue_calib_trials.csv")


if __name__ == "__main__":
    opts = ("--id", "--plan")
    skip = {sys.argv[sys.argv.index(o) + 1] for o in opts if o in sys.argv}
    files = [a for a in sys.argv[1:] if not a.startswith("--") and a not in skip]
    if "--id" not in sys.argv or not files:
        raise SystemExit(__doc__)
    for f in files:
        convert(f, sys.argv[sys.argv.index("--id") + 1], force="--force" in sys.argv,
                plan_dir=sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else None)
