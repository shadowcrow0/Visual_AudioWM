"""online/grt_nocue/ end to end: the real page in headless Chromium -> its data file -> the converter -> the lab's AGRT.py.

The no-cue project (DECISIONS 46). A shortened session (3 trials per block, durations divided by 20, no headphone
check) is driven by the simulated observer of online/grt_calib_browser_test.js (--dir=grt_nocue). What is checked is
what is this procedure's own:
  - there is no cue on the screen (no cue frame, no cue item: the recorded onsets have a start circle and a response
    screen, nothing in between) and the answer is a CORNER: the item studied at the corner that was clicked is the
    chosen item, and the calibration scores and tells Psi that item's colour bit or syllable bit;
  - the converter replays the session through AGRT.py with GRTv3_nocue_EN.py's own Psi set-up;
  - the per-trial uploads and the complete file carry this project's name.
What grt_calib's page and this one have in common (full screen, zoom, an unanswered trial, a damaged upload) is tested
on grt_calib (tests/test_grt_calib_browser.py); one run here leaves full screen to see that the shared code still
voids a trial on this page. Skipped where node or Playwright is missing.
"""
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

COND = json.load(open(os.path.join(ROOT, "online", "grt_nocue", "conditions.json"), encoding="utf-8"))
N = 3


def _run(tmp_path, query, observer):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_nocue.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), query, json.dumps(observer), "--dir=grt_nocue"],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    return raw, run.stdout


def _converted(tmp_path, raw, pid=None):
    summary = CV.convert(str(raw), new_id=pid, outdir=str(tmp_path))
    with open(tmp_path / f"{pid or 'BROWSERTEST'}_grt_nocue_online.csv", encoding="utf-8", newline="") as f:
        return summary, list(csv.DictReader(f))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("grt_nocue")
    raw, log = _run(tmp, f"maxtrials={N}&speed=20&skipcheck=1&order_seed=5", {"seed": 9, "rt": 200})
    assert "placeholder id replaced: true" in log and "form on the page: false" in log
    summary, all_rows = _converted(tmp, raw)
    with open(raw, encoding="utf-8-sig") as f:
        page_rows = [r for r in csv.DictReader(f) if r.get("task") == "wm"]
    return dict(raw=raw, tmp=tmp, summary=summary, rows=[r for r in all_rows if r["phase"] != "practice_mouse"], all_rows=all_rows, page_rows=page_rows, log=log)


def test_the_session_is_the_no_cue_project_and_both_blocks_ran(session):
    rows = session["rows"]
    assert [r["phase"] for r in session["all_rows"]] == ["practice_mouse"] * N + ["adapt_col"] * N + ["adapt_snd"] * N
    assert [int(r["trial_i"]) for r in rows] == [0, 1, 2, 72, 73, 74]
    assert {r["procedure"] for r in session["all_rows"]} == {"no_cue"} and {r["expName"] for r in rows} == {"GRTv3_nocue"}
    assert list(rows[0])[:len(CV.LAB_COLS)] == CV.LAB_COLS and list(rows[0])[-1] == "procedure"
    s = session["summary"]
    assert s["design"] == "grt_nocue" and s["version"] == COND["version"] and s["test_run"] and not s["complete"]
    assert {r["design"] for r in session["page_rows"]} == {"grt_nocue"}
    last = rows[-1]
    assert all(last[k] != "" for k in ("psi_col_alpha", "psi_snd_alpha", "final_colour_arc_lo", "final_colour_arc_hi", "final_snr_hi", "final_snr_lo"))


def test_nothing_stands_between_the_study_list_and_the_response_screen(session):
    """The recorded onsets: fixation, the four items, the mask, the start circle, the response screen. No cue frame and
    no cue item. The circle comes on when the mask ends; the response screen comes when the button is held on it."""
    T = COND["timing"]
    for r in session["page_rows"]:
        on = json.loads(r["onsets_ms"])
        assert set(on) == {"fix", "fix_off", "item0", "item1", "item2", "item3", "mask", "circle", "task"}
        ready = (max(T["start"]) + T["dur"] + T["mask_dur"]) * 1000 / 20                    # this test's speed: 20
        assert abs(on["circle"] - ready) < 40 and on["task"] >= on["circle"]
        # hold_wait_ms = the circle came on -> the button was held on it; the response screen follows within a frame or two
        assert float(r["hold_wait_ms"]) >= 0 and abs((on["task"] - on["circle"]) - float(r["hold_wait_ms"])) < 60
        assert (r["hold_ok"], r["hold_broken"]) == ("1", "0")


def test_the_answer_is_the_corner_and_the_item_studied_there_is_scored(session):
    C = COND["constants"]; slots = COND["geometry"]["names"]
    P = dict(zip(slots, COND["geometry"]["pos"])); W, H = COND["mouse"]["hit"]
    for r in session["all_rows"]:
        col = r["phase"] != "adapt_snd"                                                      # practice trials are colour trials
        x = float(r["adapt_x"]); target = int(r["target_item"])
        quad, opt = json.loads(r["quad_content"]), json.loads(r["opt_perm"])
        assert sorted(quad) == [0, 1, 2, 3] and opt == quad                                 # the "option" at a corner is the item studied there
        # no cue: the columns of a cue hold the values of a trial whose cue agrees with the probe
        assert (r["cue_valid"], r["relation"]) == ("1", "0") and int(r["cued_item"]) == target and int(r["cue_idx"]) == int(r["target_quad"]) == quad.index(target)
        assert (target & 1) == int(x > 0) if col else (target >> 1) == int(not x > 0)
        # the probe: the target's colour and the target's level, in a waveform that was not studied
        assert r["cue_color"] == (r["colour_hex_hi"] if target & 1 else r["colour_hex_lo"])
        assert float(r["probe_db"]) == float(r[f"item{target}_db"]) and len({r[f"{t}_file"] for t in ("item0", "item1", "item2", "item3", "probe")}) == 5
        # the click was inside the frame of the chosen corner (the frame is the studied square's size)
        mx, my, mt = (json.loads(r[k]) for k in ("mt_x", "mt_y", "mt_t"))
        assert abs(mx[-1] - P[r["chosen_slot"]][0]) <= W / 2 and abs(my[-1] - P[r["chosen_slot"]][1]) <= H / 2 and mt[0] == 0
        assert (mx[0] ** 2 + my[0] ** 2) ** 0.5 <= COND["mouse"]["start_radius"]
        assert (r["drag_ok"], r["mt_release_slot"], r["mt_end"]) == ("1", r["chosen_slot"], "release")
        assert r["init_limit_s"] == "" and r["init_late"] == "0"                             # no "start moving sooner" on this page
        chosen = quad[slots.index(r["chosen_slot"])]
        assert int(r["chosen_item"]) == chosen
        resp = (chosen & 1) if col else int((chosen >> 1) == 0)
        corr = int(resp == int(x > 0))
        assert (int(r["adapt_resp"]), int(r["adapt_corr"])) == (resp, corr)
        assert r["outcome"] == ("correct" if corr else "other") and r["is_correct"] == str(bool(corr))
        # two corners hold an item that is right on the calibrated dimension; either is scored correct
        right = [q for q in range(4) if ((quad[q] & 1) == (target & 1) if col else (quad[q] >> 1) == (target >> 1))]
        assert len(right) == 2 and (corr == 1) == (slots.index(r["chosen_slot"]) in right)
        if col:
            assert float(r["snr_hi"]) == float(r["snr_lo"]) == C["ADAPT_FIX_SNR"]
        else:
            assert float(r["colour_arc_lo"]) == float(r["colour_arc_hi"]) == C["ADAPT_FIX_ARC"]


def test_the_pages_psi_is_agrt_py_with_the_no_cue_programs_set_up(session):
    rep = session["summary"]["replay"]
    assert rep["n_trials"] == 2 * N and rep["proposals_different"] == [] and rep["agrees_with_agrt_py"]
    assert rep["max_abs_alpha_diff"] < 1e-11 and rep["max_rel_beta_diff"] < 1e-11 and rep["max_abs_final_diff"] < 1e-11
    assert int(session["rows"][0]["adapt_index"]) == COND["psi"]["colour"]["first_index"]   # practice trials told Psi nothing
    assert os.path.exists(session["tmp"] / "BROWSERTEST_grt_nocue_online_posterior.npy")


def test_uploads_carry_this_projects_name_and_a_lost_full_screen_voids_the_trial(tmp_path):
    """Pavlovia's own plugin against a stand-in for the server: one upload per trial under one name, then the complete
    file, all named after grt_nocue. The driver leaves full screen at the 2nd trial: the cover comes up, the trial is
    void and Psi is not told (the code shared with grt_calib, seen once on this page)."""
    raw, log = _run(tmp_path, "maxtrials=2&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "pavlovia": "running", "fsexit": [2]})
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert (up["opened"], up["closed"]) == (1, True)
    trials = [u for u in up["uploads"] if u["key"] == up["trials_key"]]
    assert len(trials) == 6 and up["uploads"][-1]["key"] == up["final_key"]
    assert up["trials_key"].startswith("grt_nocue_BROWSERTEST_SESSION_") and up["trials_key"].endswith("_trials.csv")
    assert up["final_key"].startswith("grt_nocue_BROWSERTEST_SESSION_") and "_trials" not in up["final_key"]
    summary, rows = _converted(tmp_path, raw, "NC01")
    assert [r["void"] for r in rows] == ["", "fullscreen", "", "", "", ""] and rows[1]["outcome"] == "void" and rows[1]["adapt_resp"] == ""
    assert summary["source"] == "pavlovia" and summary["display"]["void_trials"] == 1
