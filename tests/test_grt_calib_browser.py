"""online/grt_calib/ end to end: the real page in headless Chromium -> its data file -> the converter -> the lab's AGRT.py.

A shortened session (3 trials per block, durations divided by 20, no headphone check) is driven by the simulated
observer of online/grt_calib_browser_test.js. Then
  - every recorded trial is checked against the lab program's rules, re-derived here from the recorded numbers
    (which bit follows the sign of Psi's value, serial position, scoring of the calibrated dimension only, which sounds
    may share nothing within a trial);
  - the converter replays the session through AGRT.py: the page's Psi must have proposed AGRT.py's stimulus on every
    trial and hold AGRT.py's estimates.
Skipped where node or Playwright is missing. A full-length session is run by hand (see README.md of online/grt_calib/).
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

COND = json.load(open(os.path.join(ROOT, "online", "grt_calib", "conditions.json"), encoding="utf-8"))
N = 3


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    tmp = tmp_path_factory.mktemp("grt_calib")
    raw = tmp / "BROWSERTEST_grt_calib.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), f"maxtrials={N}&speed=20&skipcheck=1&order_seed=5", '{"seed": 9, "rt": 200}'],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "placeholder id replaced: true" in run.stdout and "form on the page: false" in run.stdout
    summary = CV.convert(str(raw), outdir=str(tmp))
    with open(tmp / "BROWSERTEST_grt_calib_online.csv", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    # `rows` are the calibration trials; the practice trials for the mouse come before them (all_rows has both)
    return dict(raw=raw, tmp=tmp, summary=summary, rows=[r for r in all_rows if r["phase"] != "practice_mouse"], all_rows=all_rows, log=run.stdout)


def test_both_blocks_ran_and_the_last_row_carries_the_final_levels(session):
    rows = session["rows"]
    assert [r["phase"] for r in rows] == ["adapt_col"] * N + ["adapt_snd"] * N
    assert [int(r["trial_i"]) for r in rows] == [0, 1, 2, 72, 73, 74]                     # the sound block starts at N_ADAPT_COL, as in the lab (trial_i is global)
    assert list(rows[0])[:len(CV.LAB_COLS)] == CV.LAB_COLS
    last = rows[-1]
    assert all(last[k] != "" for k in ("psi_col_alpha", "psi_col_beta", "psi_snd_alpha", "psi_snd_beta", "final_colour_arc_lo", "final_colour_arc_hi", "final_snr_hi", "final_snr_lo"))
    assert all(r["psi_col_alpha"] == "" for r in rows[:-1])                                # only on the last calibration trial (GRTv3_ada_EN.py:2549)
    assert float(last["final_snr_hi"]) > float(last["final_snr_lo"]) and float(last["final_colour_arc_hi"]) > float(last["final_colour_arc_lo"])
    s = session["summary"]
    assert s["test_run"] and not s["complete"] and s["colour"]["n_trials"] == N and s["sound"]["n_trials"] == N


def test_the_session_starts_with_practice_trials_that_psi_never_sees(session):
    """Version 4: the lab's N_MOUSE_PRACTICE practice trials for handling the mouse (cut to N by maxtrials here). They are
    colour-block trials at the two ends of the colour grid, carry negative trial numbers, are scored on the colour only,
    and Psi is neither asked nor told: the first calibration trial is at the grid point a fresh Psi proposes."""
    prac = session["all_rows"][:N]
    assert [r["phase"] for r in session["all_rows"]] == ["practice_mouse"] * N + ["adapt_col"] * N + ["adapt_snd"] * N
    assert [int(r["trial_i"]) for r in prac] == [-6, -5, -4][:N] and all(r["is_practice"] == "True" for r in prac)
    assert all(r["is_practice"] == "False" for r in session["rows"])
    xmax = max(abs(v) for v in COND["psi"]["colour"]["x"])
    for r in prac:
        assert abs(float(r["adapt_x"])) == xmax and int(r["adapt_index"]) in (0, 99) and float(r["snr_hi"]) == float(r["snr_lo"]) == COND["constants"]["ADAPT_FIX_SNR"]
        assert (r["psi_alpha"], r["psi_beta"], r["psi_next_index"]) == ("", "", "") and r["adapt_resp"] in ("0", "1")
        assert (r["outcome"] == "correct") == (r["adapt_corr"] == "1") == (r["is_correct"] == "True")
        # the answer in words: the colour and the label of the option that was clicked
        assert r["chosen_color"] == (r["colour_hex_hi"] if int(r["chosen_item"]) & 1 else r["colour_hex_lo"]) and r["chosen_label"] == r["target_label"] == "[bi]"
    assert int(session["rows"][0]["adapt_index"]) == COND["psi"]["colour"]["first_index"]
    assert session["summary"]["practice_mouse"]["n_trials"] == N and session["summary"]["replay"]["n_trials"] == 2 * N
    assert all(r["fullscreen"] == "1" and r["void"] == "" for r in session["all_rows"]) and session["summary"]["display"]["void_trials"] == 0


def test_an_unanswered_trial_gives_psi_nothing_and_the_level_is_proposed_again(tmp_path):
    """The answer limit (online only): the observer presses nothing on about half the trials. Those trials must be scored
    noresp with no key and no rt, must leave Psi's estimate where it was, and the next trial of the block must be at the
    same grid point; the replay through AGRT.py, which skips them the same way, must still agree."""
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_calib.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), "maxtrials=5&speed=20&skipcheck=1&order_seed=6", '{"seed": 4, "rt": 200, "miss": 0.5}'],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = CV.convert(str(raw), outdir=str(tmp_path))
    with open(tmp_path / "BROWSERTEST_grt_calib_online.csv", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["phase"] != "practice_mouse"]                          # the 5 practice trials come first; Psi's rules are checked on the rest
    missed = [i for i, r in enumerate(rows) if r["outcome"] == "noresp"]
    assert 0 < len(missed) < len(rows) == 10 and len(all_rows) == 15, run.stdout
    assert f"({sum(r['outcome'] == 'noresp' for r in all_rows)} left unanswered on purpose," in run.stdout   # exactly the trials the driver left alone, no accidental ones
    for i in missed:
        r = rows[i]
        assert (r["pressed_key"], r["chosen_slot"], r["chosen_item"], r["rt"], r["adapt_resp"], r["adapt_corr"]) == ("",) * 6 and r["is_correct"] == "False"
        assert int(r["psi_next_index"]) == int(r["adapt_index"])
        if i + 1 < len(rows) and rows[i + 1]["phase"] == r["phase"]:
            assert rows[i + 1]["adapt_index"] == r["adapt_index"]
        if i > 0 and rows[i - 1]["phase"] == r["phase"]:
            assert (r["psi_alpha"], r["psi_beta"]) == (rows[i - 1]["psi_alpha"], rows[i - 1]["psi_beta"])
    assert all(float(r["rt"]) < float(r["resp_limit_s"]) == 3.0 for r in rows if r["outcome"] != "noresp")
    for i in missed:                                                                        # the pointer stayed on the start circle until the limit
        r = rows[i]
        assert json.loads(r["mt_t"])[-1] == 3.0 and r["mt_init_time"] == "" and float(r["mt_hesitation"]) == 3.0 and r["init_late"] == "1"
    assert summary["replay"]["agrees_with_agrt_py"] and summary["replay"]["n_trials"] == 10
    assert summary["colour"]["n_no_response"] + summary["sound"]["n_no_response"] == len(missed)


def test_the_two_requirements_are_asked_and_recorded(session):
    assert all((r["native_english"], r["wired_headphones"]) == ("1", "1") for r in session["rows"])
    assert session["summary"]["screening"] == dict(native_english="1", wired_headphones="1", night_light_off="1", resp_limit_s="3", uses_mouse="1", pointer_fine="1",
                                                   mouse_check_refused="0")
    assert all(r["night_light_off"] == "1" for r in session["rows"]) and "night-light" in COND["text"]["ask_night"]
    assert all((r["uses_mouse"], r["pointer_type"], r["response_mode"], r["pressed_key"]) == ("1", "mouse", "mouse", "mouse") for r in session["rows"])


def test_every_trial_follows_the_lab_programs_rules(session):
    C = COND["constants"]; slots = COND["geometry"]["names"]
    for r in session["rows"]:
        col = r["phase"] == "adapt_col"
        x = float(r["adapt_x"]); target = int(r["target_item"])
        quad, tperm, opt = (json.loads(r[k]) for k in ("quad_content", "time_perm", "opt_perm"))
        assert sorted(quad) == sorted(tperm) == sorted(opt) == [0, 1, 2, 3]
        # which bit of the target follows the sign of Psi's value (:1152, :1160); the other bit is free
        assert (target & 1) == int(x > 0) if col else (target >> 1) == int(not x > 0)
        assert quad.index(target) == int(r["target_quad"]) == int(r["cue_idx"]) and int(r["cued_item"]) == target      # all calibration trials are valid
        assert tperm[int(r["target_quad"])] == int(r["target_serial"])
        # the two levels of each dimension (:1149-1151, :1157-1159)
        if col:
            assert (float(r["colour_arc_lo"]), float(r["colour_arc_hi"])) == (-abs(x), abs(x)) and float(r["snr_hi"]) == float(r["snr_lo"]) == C["ADAPT_FIX_SNR"]
            assert r["colour_hex_lo"] == COND["colour"]["lo_hex"][int(r["adapt_index"])] and r["colour_hex_hi"] == COND["colour"]["hi_hex"][int(r["adapt_index"])]
            assert all(float(r[f"{t}_db"]) == C["ADAPT_FIX_SNR"] for t in ("item0", "item1", "item2", "item3", "probe"))
        else:
            assert (float(r["snr_hi"]), float(r["snr_lo"])) == (abs(x), -abs(x)) and float(r["colour_arc_lo"]) == float(r["colour_arc_hi"]) == C["ADAPT_FIX_ARC"]
            assert all(abs(float(r[f"item{i}_db"]) - (abs(x) if C["ITEM_SNR"][i] == 0 else -abs(x))) < 1e-12 for i in range(4))
            assert float(r["probe_db"]) == float(r[f"item{target}_db"])                      # the cue item is the target's level ...
        files = [r[f"{t}_file"] for t in ("item0", "item1", "item2", "item3", "probe")]
        assert len(set(files)) == 5                                                           # ... but never a waveform that was studied
        for q, nm in enumerate(slots):                                                        # studyUR etc.: colour | sound | onset of that quadrant
            hexc, f, t = r["study" + nm].split("|")
            assert f == r[f"item{quad[q]}_file"] and t == f"t={COND['timing']['start'][tperm[q]]}"
            assert hexc == (r["colour_hex_hi"] if quad[q] & 1 else r["colour_hex_lo"])
        # the answer: key -> slot -> item, then the calibration's scoring of its own dimension only (:2337-2391)
        # the answer: the option whose frame the click was in (the last sample of the trajectory is the click)
        P = dict(zip(slots, COND["geometry"]["pos"])); W, H = COND["mouse"]["hit"]
        mx, my, mt = (json.loads(r[k]) for k in ("mt_x", "mt_y", "mt_t"))
        # mt_x / mt_y / mt_t hold everything up to the confirming click; the measures stop at the release on the option
        # (mt_end), so mt_n, the number of samples they used, is smaller, and the rest is mt_confirm_time
        assert len(mx) == len(my) == len(mt) > int(r["mt_n"]) >= 3 and mt[0] == 0 and mt == sorted(mt) and abs(mt[-1] - float(r["rt"])) < 1e-3
        assert r["mt_end"] == "release" and abs(float(r["mt_rt"]) - float(r["mt_release_ms"]) / 1000) < 1e-3
        assert abs(float(r["mt_rt"]) + float(r["mt_confirm_time"]) - float(r["rt"])) < 1e-3 and float(r["mt_confirm_time"]) > 0
        assert abs(mx[-1] - P[r["chosen_slot"]][0]) <= W / 2 and abs(my[-1] - P[r["chosen_slot"]][1]) <= H / 2
        assert (mx[0] ** 2 + my[0] ** 2) ** 0.5 <= COND["mouse"]["start_radius"]            # it starts inside the start circle
        if len(mt) > 4:                                                                     # samples are thinned (the two clicks are always kept)
            assert min(b - a for a, b in zip(mt[1:-2], mt[2:-1])) * 1000 >= COND["mouse"]["min_interval_ms"] - 0.2
        assert 0 < float(r["mt_init_time"]) <= float(r["rt"]) and float(r["mt_hesitation"]) >= float(r["mt_init_time"])
        assert abs(float(r["mt_init_time"]) * 1000 - float(r["mt_init_ms"])) < 2 and r["init_limit_s"] == "1" and r["init_late"] == "0"
        # the start circle was held until the options came: nothing let go (at this test's speed the cue item is due 50 ms
        # after the circle appears, so whether it had to wait for the press is not asserted here)
        assert (r["hold_ok"], r["hold_broken"]) == ("1", "0")
        # the answer is a drag: the button was let go on the option that was then clicked, before the click
        assert (r["drag_ok"], r["mt_release_slot"], r["mt_releases"]) == ("1", r["chosen_slot"], "1") and 0 < float(r["mt_release_ms"]) / 1000 < float(r["rt"])
        chosen = opt[slots.index(r["chosen_slot"])]
        assert int(r["chosen_item"]) == chosen
        resp = (chosen & 1) if col else int((chosen >> 1) == 0)
        corr = int(resp == int(x > 0))
        assert (int(r["adapt_resp"]), int(r["adapt_corr"])) == (resp, corr)
        assert r["outcome"] == ("correct" if corr else "other") and r["is_correct"] == str(bool(corr))
        assert r["err_rel"] == ("" if chosen == target else str(chosen ^ target))             # left as first scored, as the lab leaves it
        assert 0 < float(r["rt"]) < 5 and r["expName"] == "GRTv3_ada" and r["source"] == "local download"
        assert r["snd_probe"].startswith(f"bi|{float(r['probe_db']):+.2f}dB|seed={r['probe_seed']}|")


def test_the_pages_psi_is_agrt_py(session):
    rep = session["summary"]["replay"]
    assert rep["n_trials"] == 2 * N and rep["proposals_different"] == [] and rep["agrees_with_agrt_py"]
    assert rep["max_abs_alpha_diff"] < 1e-11 and rep["max_rel_beta_diff"] < 1e-11 and rep["max_abs_final_diff"] < 1e-11
    import numpy as np
    post = np.load(session["tmp"] / "BROWSERTEST_grt_calib_online_posterior.npy")
    assert post.shape == (2, 1, 100, 100, 1) and np.allclose(post.sum(axis=(1, 2, 3, 4)), 1.0)       # two posteriors over (alpha, beta), as AGRT.py:422 saves them


def test_a_generated_id_needs_a_code_and_a_session_is_never_overwritten(session, tmp_path):
    text = session["raw"].read_text(encoding="utf-8").replace(',"link",', ',"generated",')
    src = tmp_path / "P20990101_000000_grt_calib.csv"
    src.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="--id"):
        CV.convert(str(src), outdir=str(tmp_path), do_replay=False)
    CV.convert(str(src), new_id="GCTEST", outdir=str(tmp_path), do_replay=False)
    assert (tmp_path / "GCTEST_grt_calib_online.csv").exists() and not (tmp_path / "GCTEST_grt_calib_online_posterior.npy").exists()
    other = tmp_path / "other.csv"
    assert ',"generated",' in text and (',"other",' in text or ',"correct",' in text)
    other.write_text(text.replace(',"other",', ',"correct",', 1) if ',"other",' in text else text.replace(',"correct",', ',"other",', 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        CV.convert(str(other), new_id="GCTEST", outdir=str(tmp_path), do_replay=False)


def test_a_damaged_upload_stops_the_page_with_a_message_naming_the_file(session):
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), "--failures"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and run.stdout.count("\nok ") + run.stdout.startswith("ok ") == 5, run.stdout + run.stderr


def test_detours_and_pauses_show_in_the_measures(tmp_path):
    """The driver makes, on some trials, a detour towards another option and, on some, a 250 ms stop half-way. The measures
    computed from the recorded samples (by mouse_measures, the function the lab program uses) must show exactly those."""
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_calib.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), "maxtrials=6&speed=8&skipcheck=1&order_seed=5",
                          '{"seed": 9, "rt": 200, "detour": 0.4, "pause": 0.4}'], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    import re
    n_det, n_pause = (int(v) for v in re.search(r"(\d+) with a detour, (\d+) with a pause", run.stdout).groups())
    CV.convert(str(raw), outdir=str(tmp_path))
    with open(tmp_path / "BROWSERTEST_grt_calib_online.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 and 0 < n_det < 18 and 0 < n_pause < 18                          # 6 practice + 6 colour + 6 sound
    det = [r for r in rows if r["mt_changed_mind"] == "1"]
    assert len(det) == n_det and all(3.5 < float(r["mt_MAD"]) < 4.5 for r in det)          # 40 % of the 10 deg to another option
    assert all(float(r["mt_MAD"]) < 0.1 for r in rows if r["mt_changed_mind"] == "0")       # the others go straight
    paused = [r for r in rows if int(r["mt_n_pauses"]) > 0]
    assert len(paused) == n_pause and all(0.2 < float(r["mt_pause_time"]) < 0.35 for r in paused)
    assert all(abs(float(r["mt_hesitation"]) - float(r["mt_init_time"]) - float(r["mt_pause_time"])) < 1e-9 for r in rows)
    assert all(r["mt_init_slot"] == r["chosen_slot"] for r in rows if r["mt_changed_mind"] == "0")


def test_a_button_let_go_early_or_pressed_late_is_recorded(tmp_path):
    """The start circle has to be held from before the cue item until the options appear. The driver lets go early on some
    trials and presses late on others: the first must be flagged hold_ok = 0, the second must delay the cue item."""
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_calib.csv"
    # speed 2, not more: the cue item then lasts 0.5 s, so "half-way through it" is a moment the driver can hit under load
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), "maxtrials=6&speed=2&skipcheck=1&order_seed=5",
                          '{"seed": 9, "rt": 200, "letgo": 0.3, "latepress": 0.3, "earlyrelease": 0.3}'], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    import re
    n_letgo, n_late, n_early = (int(v) for v in re.search(r"(\d+) button let go early, (\d+) pressed late, (\d+) let go half-way", run.stdout).groups())
    CV.convert(str(raw), outdir=str(tmp_path))
    with open(tmp_path / "BROWSERTEST_grt_calib_online.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 and 0 < n_letgo < 18 and 0 < n_late < 18                         # 6 practice + 6 colour + 6 sound
    assert sum(r["hold_ok"] == "0" for r in rows) == n_letgo and all((r["hold_ok"] == "0") == (int(r["hold_broken"]) > 0) for r in rows)
    assert sum(float(r["hold_wait_ms"]) > 50 for r in rows) == n_late
    assert all(r["outcome"] != "noresp" for r in rows)                                    # the trial goes on either way
    # a button let go on the way, on no option, is not an answer: the trial is answered by the click and flagged drag_ok = 0
    early = [r for r in rows if r["hold_ok"] == "1" and r["drag_ok"] == "0"]
    assert len(early) == n_early > 0 and all(r["mt_release_slot"] == "" and float(r["mt_release_ms"]) / 1000 < float(r["rt"]) for r in early)
    assert all(r["drag_ok"] == "0" for r in rows if r["hold_ok"] == "0")                  # no drag without the hold


def _run(tmp_path, query, observer):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp_path / "BROWSERTEST_grt_calib.csv"
    run = subprocess.run(["node", os.path.join(ROOT, "online", "grt_calib_browser_test.js"), str(raw), query, json.dumps(observer)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    return raw, run.stdout


def _converted(tmp_path, raw, pid=None):
    summary = CV.convert(str(raw), new_id=pid, outdir=str(tmp_path))
    with open(tmp_path / f"{pid or 'BROWSERTEST'}_grt_calib_online.csv", encoding="utf-8", newline="") as f:
        return summary, list(csv.DictReader(f))


def test_leaving_full_screen_or_zooming_stops_the_task_and_voids_the_trial(tmp_path):
    """Version 4. The driver leaves full screen at the 2nd working-memory trial (a practice trial) and changes the device
    pixel ratio, which is what a browser zoom does, at the 5th (a colour trial). Each time the cover must come up, the
    trial must be recorded as void, Psi must not be told, and the same level must be proposed again."""
    raw, log = _run(tmp_path, "maxtrials=3&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "fsexit": [2], "zoom": [5]})
    assert "full screen left 1x (driver: 1), zoom seen 1x (driver: 1), void trials 2" in log and "9 of 9 trials in full screen" in log
    summary, rows = _converted(tmp_path, raw)
    assert [r["void"] for r in rows] == ["", "fullscreen", "", "", "zoom", "", "", "", ""]
    for i in (1, 4):
        r = rows[i]
        assert r["outcome"] == "void" and r["is_correct"] == "False" and (r["adapt_resp"], r["adapt_corr"]) == ("", "")
        assert r["chosen_slot"] != "" and r["chosen_color"] != ""                         # what was clicked is kept
    z = rows[4]
    assert z["phase"] == "adapt_col" and rows[5]["adapt_index"] == z["adapt_index"] == z["psi_next_index"] and (z["psi_alpha"], z["psi_beta"]) == (rows[3]["psi_alpha"], rows[3]["psi_beta"])
    assert [r["fs_exits"] for r in rows] == ["0"] + ["1"] * 8 and [r["zoom_events"] for r in rows] == ["0"] * 4 + ["1"] * 5
    assert all(r["fullscreen"] == "1" and float(r["zoom_seen"]) == 1.0 and float(r["device_pixel_ratio"]) == float(r["dpr_start"]) for r in rows)   # every trial ended back in full screen at 100 %
    d = summary["display"]
    assert (d["full_screen_left"], d["zoom_seen_times"], d["void_trials"], d["trials_fullscreen"]) == (1, 1, 2, 9)
    assert summary["colour"]["n_void"] == 1 and summary["colour"]["n_no_response"] == 0 and summary["practice_mouse"]["n_void"] == 1
    assert summary["replay"]["agrees_with_agrt_py"] and summary["replay"]["n_trials"] == 6


def test_every_trial_is_sent_to_pavlovia_and_a_refused_upload_is_made_up_for(tmp_path):
    """Version 4. Pavlovia's own plugin (tests/fixtures/, the file the page loads from lib.pavlovia.org) runs against a
    stand-in for the server that keeps every upload. After each working-memory trial the data so far must arrive under
    one unchanging name; uploads 2 and 3 are refused on purpose and the next one must carry everything; the plugin's
    complete file comes last, and the per-trial file must hold the same trials as the complete one.
    What this cannot show is what the real server does with repeated uploads of one name (see README)."""
    raw, log = _run(tmp_path, "maxtrials=3&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "pavlovia": "running", "failuploads": [2, 3]})
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert (up["opened"], up["closed"]) == (1, True)
    trials = [u for u in up["uploads"] if u["key"] == up["trials_key"]]
    final = [u for u in up["uploads"] if u["key"] == up["final_key"]]
    assert len(trials) == 9 and len(final) == 1 and up["uploads"][-1]["key"] == up["final_key"] and len(up["uploads"]) == 10   # one per trial, then the complete file
    assert up["trials_key"].startswith("grt_calib_BROWSERTEST_SESSION_") and up["trials_key"].endswith("_trials.csv")
    assert up["final_key"].startswith("grt_calib_BROWSERTEST_SESSION_") and up["final_key"].endswith(".csv") and "_trials" not in up["final_key"]
    assert [u["refused"] for u in trials] == [False, True, True] + [False] * 6
    assert all(b["rows"] > a["rows"] and b["bytes"] > a["bytes"] for a, b in zip(trials, trials[1:]))        # every upload is everything so far
    s_full, full = _converted(tmp_path, raw, "FULL")
    s_part, part = _converted(tmp_path, str(raw)[:-4] + "_trials.csv", "PART")
    assert s_full["file_kind"] == "complete file" and s_part["file_kind"] == "per-trial upload" and s_full["source"] == s_part["source"] == "pavlovia"
    strip = lambda rows: [{k: v for k, v in r.items() if k != "participant"} for r in rows]                 # noqa: E731
    assert strip(full) == strip(part) and len(full) == 9
    # each row says what had happened to the uploads BEFORE its own: 0 at first, then the two failures, then all made up for
    assert [(r["save_ok"], r["save_fail"]) for r in full] == [("0", "0"), ("1", "0"), ("1", "1"), ("1", "2"), ("2", "2"), ("3", "2"), ("4", "2"), ("5", "2"), ("6", "2")]
    assert s_full["uploads_before_last_trial"] == dict(ok="6", failed="2")


def test_a_prolific_participant_is_recorded_and_sent_back_with_the_completion_code(tmp_path):
    """Version 7. The link carries Prolific's three parameters: they are in every row, and when the plugin has sent the
    complete file and closed the session the page goes to Prolific with the plan's completion code, without the browser
    asking "leave this page?" (the plugin's own question, which it never withdraws). A plan without a code sends nobody
    anywhere (the committed plan has none)."""
    raw, log = _run(tmp_path, "maxtrials=1&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "pavlovia": "running", "prolific": "C1TEST99"})
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    pro = json.load(open(str(raw) + ".prolific.json", encoding="utf-8"))
    assert up["closed"] is True and up["final_key"] and pro["url"] == "https://app.prolific.com/submissions/complete?cc=C1TEST99" and pro["asked"] == 0
    with open(raw, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert {(r["prolific_pid"], r["prolific_study_id"], r["prolific_session_id"]) for r in rows} == {("5f0000000000000000000abc", "6a0000000000000000000def", "0x1234567890abcdef")}
    summary, _ = _converted(tmp_path, raw, "PRO1")
    assert summary["prolific"]["prolific_pid"] == "5f0000000000000000000abc"
    sub = tmp_path / "nocode"
    sub.mkdir()
    raw2, log2 = _run(sub, "maxtrials=1&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "pavlovia": "pilot", "prolific": True})
    pro2 = json.load(open(str(raw2) + ".prolific.json", encoding="utf-8"))
    assert pro2["url"] is None and "Your Prolific ID has been recorded" in pro2["end_text"]


def test_a_pilot_run_sends_nothing_trial_by_trial(tmp_path):
    """The plugin does not upload in a pilot run (it offers the file for download); the page follows the same rule."""
    raw, log = _run(tmp_path, "maxtrials=2&speed=6&skipcheck=1&order_seed=7", {"seed": 9, "rt": 200, "pavlovia": "pilot"})
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert (up["opened"], up["closed"], up["uploads"], up["trials_key"], up["final_key"]) == (1, True, [], None, None)
    assert up["download"].startswith("grt_calib_BROWSERTEST_SESSION_") and "offered for download" in log
    summary, rows = _converted(tmp_path, raw)                                              # the downloaded file is the complete session
    assert len(rows) == 6 and all((r["save_ok"], r["save_fail"]) == ("0", "0") for r in rows) and summary["file_kind"] == "complete file"


def test_the_upload_is_the_request_pavlovias_plugin_makes():
    """The per-trial upload is written after the plugin's own _uploadData; if the plugin's lines change, look again."""
    plugin = open(os.path.join(ROOT, "tests", "fixtures", "jspsych-7-pavlovia-2022.1.1.js"), encoding="utf-8").read()
    page = open(os.path.join(ROOT, "online", "grt_calib", "experiment.js"), encoding="utf-8").read()
    html = open(os.path.join(ROOT, "online", "grt_calib", "index.html"), encoding="utf-8").read()
    assert "https://lib.pavlovia.org/jspsych-7-pavlovia-2022.1.1.js" in html and 'PavloviaPlugin.version = "2022.1.1";' in plugin
    for line in ("PavloviaPlugin._config.pavlovia.URL + '/api/v2/experiments/' + PavloviaPlugin._config.gitlab.projectId + '/sessions/' + PavloviaPlugin._config.session.token + '/results'",
                 "formData.append('key', key);", "formData.append('value', value);",
                 "if (PavloviaPlugin._config.experiment.status === 'RUNNING' && !PavloviaPlugin._serverMsg.has('__pilotToken'))"):
        assert line in plugin, line
    for line in ('c.pavlovia.URL + "/api/v2/experiments/" + c.gitlab.projectId + "/sessions/" + c.session.token + "/results"',
                 'form.append("key", saver.key); form.append("value", jsPsych.data.get().csv());',
                 'c.experiment.status === "RUNNING" && !(m && m.has("__pilotToken"))', 'hooks.row = d => { if (d.task === "wm") saveNow(); };',
                 'command: "finish", participantId: PID'):
        assert line in page, line
