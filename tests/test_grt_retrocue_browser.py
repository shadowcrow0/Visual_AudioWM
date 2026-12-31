"""online/grt_retrocue/ end to end: the real page in headless Chromium -> its data file -> the converter -> the lab's AGRT.py.

The retro-cue project (DECISIONS 55). A shortened session (3 trials per block, durations divided by 20, no headphone
check) is driven by the simulated observer of online/grt_calib_browser_test.js (--dir=grt_retrocue). What is checked
is what is this procedure's own:
  - the session goes on after the calibration: practice with the cue, then the main blocks;
  - the plan the page draws for them is the lab program's (every block: 9 trials per item x serial-position cell and
    72 valid / 36 invalid / 36 without a cue);
  - on every trial the four items have the four shape x noise combinations, a pulsing item plays a pulsing file, the
    cue fits the cued item and lasts cue_dur, the probe has the form the plan names;
  - practice and main trials are scored as memory trials, Psi is not told, and they are played at the participant's
    own levels (colours from the lab's table, sounds at the pre-mixed levels nearest to the estimates);
  - letting the button go during the cue is counted and the trial goes on;
  - the per-trial uploads and the complete file carry this project's name.
What this page shares with grt_calib and grt_nocue (full screen, zoom, an unanswered trial, a damaged upload) is
tested there. Skipped where node or Playwright is missing.
"""
import collections
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "online"))
import pavlovia_to_grt_calib_csv as CV  # noqa: E402

COND = json.load(open(os.path.join(ROOT, "online", "grt_retrocue", "conditions.json"), encoding="utf-8"))
N, SPEED = 3, 20
BLOCKS = COND["main"]["blocks"]


def _run(tmp_path, query, observer):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_retrocue.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), query, json.dumps(observer), "--dir=grt_retrocue"],
                         cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    return raw, run.stdout


def _converted(tmp_path, raw, pid=None):
    summary = CV.convert(str(raw), new_id=pid, outdir=str(tmp_path))
    with open(tmp_path / f"{pid or 'BROWSERTEST'}_grt_retrocue_online.csv", encoding="utf-8", newline="") as f:
        return summary, list(csv.DictReader(f))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("grt_retrocue")
    raw, log = _run(tmp, f"maxtrials={N}&speed={SPEED}&skipcheck=1&order_seed=5", {"seed": 9, "rt": 200})
    assert "placeholder id replaced: true" in log and "form on the page: false" in log
    summary, rows = _converted(tmp, raw)
    with open(raw, encoding="utf-8-sig") as f:
        page_rows = [r for r in csv.DictReader(f) if r.get("task") == "wm"]
    plan = json.load(open(str(raw) + ".plan.json", encoding="utf-8"))
    return dict(raw=raw, tmp=tmp, summary=summary, rows=rows, page_rows=page_rows, plan=plan, log=log)


def test_the_session_goes_on_after_the_calibration_with_practice_and_main_blocks(session):
    rows = session["rows"]
    assert [r["phase"] for r in rows] == ["practice_mouse"] * N + ["adapt_col"] * N + ["adapt_snd"] * N + ["practice"] * N + ["main"] * (BLOCKS * N)
    n_cal = COND["constants"]["N_ADAPT"]; first_main = n_cal + COND["practice_wm"]["n"]
    assert [int(r["trial_i"]) for r in rows] == [-6, -5, -4, 0, 1, 2, 72, 73, 74] + [n_cal + i for i in range(N)] \
        + [first_main + b * COND["main"]["block_size"] + i for b in range(BLOCKS) for i in range(N)]
    assert [r["block"] for r in rows if r["phase"] == "main"] == [str(b + 1) for b in range(BLOCKS) for _ in range(N)]
    assert {r["procedure"] for r in rows} == {"retro_cue"} and {r["expName"] for r in rows} == {"GRTv3_retrocue"}
    assert [r["is_practice"] for r in rows] == ["True"] * N + ["False"] * (2 * N) + ["True"] * N + ["False"] * (BLOCKS * N)
    assert list(rows[0])[:len(CV.LAB_COLS)] == CV.LAB_COLS and list(rows[0])[-len(CV.DESIGNS["grt_retrocue"]["extra_cols"]):] == CV.DESIGNS["grt_retrocue"]["extra_cols"]
    s = session["summary"]
    assert s["design"] == "grt_retrocue" and s["version"] == COND["version"] and s["test_run"] and not s["complete"]
    assert s["practice"]["n_trials"] == N and s["main"]["n_trials"] == BLOCKS * N
    assert {r["design"] for r in session["page_rows"]} == {"grt_retrocue"}


def test_the_plan_the_page_draws_is_the_lab_programs(session):
    """The whole plan (not only the trials this short session ran). GRTv3_retrocue_EN.py: tests/test_grt_retrocue_lab.py."""
    main, prac = session["plan"]["main"], session["plan"]["practice"]
    M = COND["main"]; cells = [(i, s) for i in range(4) for s in range(4)]
    assert len(main) == M["lab_blocks"] and all(len(b) == M["block_size"] for b in main)
    for b in main:
        assert collections.Counter(t["cue_type"] for t in b) == {"valid": 72, "invalid": 36, "none": 36}
        assert collections.Counter((t["item"], t["serial"]) for t in b) == {c: 9 for c in cells}
        per = collections.Counter((t["cue_type"], t["item"], t["serial"]) for t in b)
        assert all(per[("valid",) + c] in (4, 5) and per[("invalid",) + c] in (2, 3) and per[("none",) + c] in (2, 3) for c in cells)
    flat = [t for b in main for t in b]
    assert collections.Counter((t["cue_type"], t["item"], t["serial"]) for t in flat) == {(ty,) + c: n for ty, n in M["per_cell"].items() for c in cells}
    assert collections.Counter((t["item"], t["serial"], t["relation"]) for t in flat if t["cue_type"] == "invalid") == {c + (r,): 3 for c in cells for r in (1, 2, 3)}
    assert all(t["relation"] == 0 for t in flat if t["cue_type"] != "invalid")
    assert [t["cue_type"] for t in main[0][:20]] != sorted(t["cue_type"] for t in main[0][:20])            # shuffled within the block
    assert len(prac) == 15 and collections.Counter(t["cue_type"] for t in prac) == {"valid": 7, "invalid": 4, "none": 4}
    assert len({(t["item"], t["serial"]) for t in prac}) == 15 and all((t["relation"] in (1, 2, 3)) == (t["cue_type"] == "invalid") for t in prac)
    # the rows that ran are the first trials of that plan
    ran = [r for r in session["rows"] if r["phase"] == "main"]
    want = [t for b in main[:BLOCKS] for t in b[:N]]
    assert [(r["cue_type"], int(r["target_item"]), int(r["relation"]), int(r["target_serial"])) for r in ran] == [(t["cue_type"], t["item"], t["relation"], t["serial"]) for t in want]


def test_shapes_noise_kinds_cue_and_probe_on_every_trial(session):
    C, T = COND["constants"], COND["timing"]
    for r, p in zip(session["rows"], session["page_rows"]):
        memory = r["phase"] in ("practice", "main")
        shape, kind = eval(r["item_shape"]), eval(r["item_kind"])
        assert sorted(zip(shape, kind)) == sorted((s, k) for s in C["SHAPES"] for k in C["NOISE_KINDS"])          # the four combinations, one per item
        for i in range(4):                                                                                         # a pulsing item plays a pulsing file
            assert p[f"item{i}_file"].startswith("p") == (kind[i] == "pulsing") and (f"|{kind[i]}" in r[f"snd_item{i}"]) == (kind[i] == "pulsing")
        target = int(r["target_item"]); quad = eval(r["quad_content"])
        if not memory:
            assert r["cue_type"] == "none"
        if r["cue_type"] == "none":
            assert (r["cue_valid"], r["cued_item"], r["cue_idx"], r["cue_shape"], r["cue_kind"], r["cue_noise"], r["POS_cue"], r["cued_snr"]) == ("",) * 8
        else:
            cued = int(r["cued_item"])
            assert cued == target ^ int(r["relation"]) and (r["cue_type"] == "valid") == (cued == target) == (r["cue_valid"] == "1")
            assert (r["cue_shape"], r["cue_kind"]) == (shape[cued], kind[cued]) and int(r["cue_idx"]) == quad.index(cued)
            assert r["cue_noise"].startswith(f"noise_alone|{kind[cued]}|{T['cue_dur']:g}s|seed=") and p["cue_file"].startswith(f"cue_{kind[cued]}_")
        # the probe: neutral before the practice; afterwards as the plan's PROBE_FORM says
        form = C["PROBE_FORM"] if memory else C["PREMAIN_PROBE_FORM"]
        want = (shape[target], kind[target]) if form == "as_studied" else ("diamond", "steady")
        assert (r["probe_form"], r["probe_shape"], r["probe_kind"]) == (form,) + want and p["probe_file"].startswith("p") == (want[1] == "pulsing")
        assert float(p["probe_db"]) == float(p[f"item{target}_db"]) and len({p[f"{t}_file"] for t in ("item0", "item1", "item2", "item3", "probe")}) == 5
        # the cue interval: start circle -> cue -> response screen, on every trial (a fixation cross where there is no cue)
        on = json.loads(p["onsets_ms"])
        assert set(on) == {"fix", "fix_off", "item0", "item1", "item2", "item3", "mask", "circle", "cue", "cue_off", "task"}
        assert on["circle"] <= on["cue"] < on["cue_off"] <= on["task"]
        assert abs((on["task"] - on["cue"]) - 1000 * (T["cue_dur"] + T["cue_gap"]) / SPEED) < 12                    # within a frame
        assert abs(float(r["cue_dur_measured"]) - (T["cue_dur"] + T["cue_gap"]) / SPEED) < 0.012 and (float(r["cue_dur"]), float(r["cue_gap"])) == (T["cue_dur"], T["cue_gap"])
        assert (r["hold_ok"], r["hold_broken"]) == ("1", "0")


def test_practice_and_main_trials_are_memory_trials_at_the_participants_own_levels(session):
    rows = session["rows"]; rep = session["summary"]["replay"]; C = COND["constants"]; slots = COND["geometry"]["names"]
    cal = [r for r in rows if r["phase"] == "adapt_snd"][-1]
    x = COND["psi"]["sound"]["x"]
    played = [min(x, key=lambda v: abs(v - float(cal[k]))) for k in ("final_snr_hi", "final_snr_lo")]
    assert [float(cal["main_snr_hi"]), float(cal["main_snr_lo"])] == played and all(abs(p - float(cal[k])) <= 0.5 * (x[1] - x[0]) + 1e-9 for p, k in zip(played, ("final_snr_hi", "final_snr_lo")))
    hexes = [rep["agrt_py"]["final_colour_hex_lo"], rep["agrt_py"]["final_colour_hex_hi"]]                         # the lab's colour_for at the lab's estimates
    seen = collections.Counter()
    for r in [r for r in rows if r["phase"] in ("practice", "main")]:
        assert [float(r["snr_hi"]), float(r["snr_lo"])] == played and [r["colour_hex_lo"], r["colour_hex_hi"]] == hexes
        assert [float(r["colour_arc_lo"]), float(r["colour_arc_hi"])] == [float(cal["final_colour_arc_lo"]), float(cal["final_colour_arc_hi"])]
        target, quad = int(r["target_item"]), eval(r["quad_content"])
        assert eval(r["opt_perm"]) == quad and r["cue_color"] == hexes[target & 1]
        for i in range(4):
            assert f"|{played[C['ITEM_SNR'][i]]:+.2f}dB|" in r[f"snd_item{i}"]
        chosen = quad[slots.index(r["chosen_slot"])]
        assert int(r["chosen_item"]) == chosen
        want = "correct" if chosen == target else "intrusion" if (r["cue_type"] == "invalid" and chosen == int(r["cued_item"])) else "other"
        assert r["outcome"] == want and r["is_correct"] == str(want == "correct") and (r["err_rel"] == "") == (want == "correct")
        assert (r["adapt_x"], r["adapt_resp"], r["adapt_corr"], r["psi_alpha"], r["adapt_index"]) == ("",) * 5      # Psi has finished
        seen[r["cue_type"]] += 1
    assert set(seen) == {"valid", "invalid", "none"}                                                                 # this seed's short session has all three
    assert rep["n_trials"] == 2 * N and rep["proposals_different"] == [] and rep["agrees_with_agrt_py"] and rep["max_abs_final_diff"] < 1e-11
    m = session["summary"]["main"]
    assert sum(c["n_trials"] for c in m["by_cue_type"].values()) == BLOCKS * N and sum(c["correct"] for c in m["by_cue_type"].values()) == sum(r["outcome"] == "correct" for r in rows if r["phase"] == "main")


def test_calibration_trials_are_scored_on_one_dimension_as_in_the_other_pages(session):
    for r in [r for r in session["rows"] if r["phase"] in ("practice_mouse", "adapt_col", "adapt_snd")]:
        col = r["phase"] != "adapt_snd"; x = float(r["adapt_x"]); quad = eval(r["quad_content"])
        chosen = quad[COND["geometry"]["names"].index(r["chosen_slot"])]
        resp = (chosen & 1) if col else int((chosen >> 1) == 0)
        assert (int(r["adapt_resp"]), int(r["adapt_corr"])) == (resp, int(resp == int(x > 0))) and r["outcome"] == ("correct" if resp == int(x > 0) else "other")
        assert (float(r["snr_hi"]) == float(r["snr_lo"]) == COND["constants"]["ADAPT_FIX_SNR"]) if col else (float(r["snr_hi"]) == -float(r["snr_lo"]) == abs(x))


def test_letting_go_during_the_cue_is_counted_and_uploads_carry_this_projects_name(tmp_path):
    """The driver lets the button go half-way through every cue interval: the response screen comes all the same, the
    trial is answered, hold_ok is 0 and hold_broken counts it. Pavlovia's own plugin against a stand-in for the server:
    one upload per trial under one name, then the complete file, all named after grt_retrocue."""
    raw, log = _run(tmp_path, "maxtrials=2&speed=4&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "letgo": 1, "pavlovia": "running"})
    summary, rows = _converted(tmp_path, raw, "RC01")
    n = 2 * (4 + BLOCKS)
    assert len(rows) == n and all(r["chosen_slot"] in COND["geometry"]["names"] for r in rows)
    assert all((r["hold_ok"], r["drag_ok"]) == ("0", "0") and int(r["hold_broken"]) >= 1 for r in rows)
    assert summary["main"]["hold_broken_trials"] == 2 * BLOCKS and summary["source"] == "pavlovia"
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert (up["opened"], up["closed"]) == (1, True)
    trials = [u for u in up["uploads"] if u["key"] == up["trials_key"]]
    assert len(trials) == n and up["uploads"][-1]["key"] == up["final_key"]
    assert up["trials_key"].startswith("grt_retrocue_BROWSERTEST_SESSION_") and up["trials_key"].endswith("_trials.csv")
    assert up["final_key"].startswith("grt_retrocue_BROWSERTEST_SESSION_") and "_trials" not in up["final_key"]
