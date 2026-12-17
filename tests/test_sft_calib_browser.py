"""The two online SFT projects run in headless Chromium: the page fits the calibration model itself; online/sft_main/
then builds part 3 from the result, online/sft_calib/ (the adaptive procedure only) ends after the two fits.

One shortened session of sft_main (14 warm-up and 14 calibration trials per dimension, one practice set and one set of part 3, the
study phase sped up) with the driver's default answers (right, except every 7th probe wrong and every 25th unanswered),
so that both fits really run in the browser. Then:

  * the fits: the trials the page selected are the lab's selection, and the SAME trials given to the module in node
    give the SAME numbers to the last bit (a WebAssembly module computes the same thing in every engine);
  * part 3: every row shows the stimuli the plan gives for the levels that came out of the two fits (the converter
    checks each row with resolve_set and would refuse the file otherwise);
  * the converter writes the lab's three files.

A second, shorter session is given its levels in the link and one trial per dimension: the fits cannot run, the page
says so in the data and part 3 still runs.

A third one is the calibration project with the same link as the first: the same trials, the same answers, so the same
two fits to the last bit, and no part 3.

Plan version 6 (DECISIONS 43) adds three more sessions:
  * full screen left during a calibration trial and during the study of a set, a zoom during another trial: those
    trials are void, the fit does not count them, the next trial waits for the cover to go;
  * Pavlovia's real plugin against a stand-in server, with Prolific's parameters in the link: every probe is followed by
    an upload under ONE file name, a refused upload is made up by the next one, the complete file comes at the end, and
    the page then goes to Prolific with the plan's completion code without the browser asking;
  * a Prolific participant who answers "no" to a requirement: the session ends, nothing is sent anywhere, and the page
    tells them to return the submission.
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "online"))
import pavlovia_to_sft_calib_csv as C  # noqa: E402

COND = json.load(open(os.path.join(ROOT, "online", "sft_main", "conditions.json"), encoding="utf-8"))
FIRST = "maxtrials=14&maxsets=1&skipcheck=1&order_seed=5&speed=8"


def run_page(tmp, query, project="sft_main", opt=None):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")
    raw = tmp / "session.csv"
    cmd = ["node", os.path.join(ROOT, "online", "sft_calib_browser_test.js"), str(raw), query, f"--dir={project}"] + ([f"--opt={json.dumps(opt)}"] if opt else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "page errors: 0" in r.stdout, r.stdout + r.stderr
    with open(raw, encoding="utf-8-sig") as f:
        return raw, list(csv.DictReader(f))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sft_calib")
    raw, rows = run_page(tmp, FIRST)
    return dict(tmp=tmp, raw=raw, rows=rows)


def test_both_fits_ran_in_the_browser_on_the_labs_selection_of_trials(session):
    rows = session["rows"]
    fits = {r["dim"]: r for r in rows if r["task"] == "sft_fit"}
    assert list(fits) == ["colour", "audio"]
    calls = []
    for dim, f in fits.items():
        cal = [r for r in rows if r["task"] == "sft_calib" and r["phase"] == "calib" and r["dim"] == dim]
        assert len(cal) == 14
        use = [r for r in cal if r["other"] == "T" and r["is_match"] == "0" and C.val(r["key"]) is not None
               and COND["rt_min_s"] <= float(r["rt"]) / 1000 <= COND["rt_max_s"]]          # SFT_WM_nochange_EN.py:349-350
        assert f["source"] == "fit" and int(f["n_used"]) == len(use) >= 6, (dim, f["source"], f["n_used"], len(use))
        same = [r for r in cal if r["other"] == "T" and r["is_match"] == "1" and C.val(r["key"]) is not None]
        assert C.val(f["false_alarm"]) is None if not same else abs(float(f["false_alarm"]) - sum(r["key"] == "n" for r in same) / len(same)) < 1e-12
        calls.append(dict(fn="fitPoints", args=dict(xs=[float(r["x"]) for r in use], rts=[float(r["rt"]) / 1000 for r in use], corrects=[int(float(r["correct"])) for r in use],
                                                    dim=dim, levels=COND["levels"][dim], **{k: COND["fit"][k] for k in ("tune", "draws", "chains", "target_accept", "plateau", "seed")})))
    node = json.loads(subprocess.run(["node", os.path.join(ROOT, "online", "sft_fit_wasm", "run_node.js")], input=json.dumps(dict(calls=calls)),
                                     capture_output=True, text=True, check=True).stdout)
    for (dim, f), n in zip(fits.items(), node):
        assert (float(f["high"]), float(f["low"]), int(f["in_range"])) == (float(n["high"]), float(n["low"]), int(n["in_range"])), dim      # bit for bit
        assert json.loads(f["warnings"]) == n["warnings"]
        e_page, e_node = json.loads(f["extra"]), n["extra"]
        for k in ("x50_median", "plateau_median", "x50_unsolved", "params", "varZ", "divergences", "rhat_max", "gradient_evals", "n_used", "method", "rule"):
            assert e_page[k] == (e_node[k] if not isinstance(e_node[k], str) or e_node[k] not in ("NaN",) else e_page[k]) or str(e_page[k]) == str(e_node[k]), (dim, k)
        lo, hi = min(COND["levels"][dim]), max(COND["levels"][dim])
        assert lo <= float(f["low"]) <= float(f["high"]) <= hi and 0 < int(f["fit_ms"]) < 60000


def test_part_3_runs_at_the_levels_the_fits_gave(session, monkeypatch):
    rows = session["rows"]
    fits = {r["dim"]: r for r in rows if r["task"] == "sft_fit"}
    dfp = [r for r in rows if r["task"] == "sft_dfp"]
    assert len(dfp) == 32 and {r["block"] for r in dfp} == {"0", "1"}
    want = (float(fits["colour"]["high"]), float(fits["colour"]["low"]), float(fits["audio"]["high"]), float(fits["audio"]["low"]))
    assert {(float(r["dfp_de_h"]), float(r["dfp_de_l"]), float(r["dfp_dp_h"]), float(r["dfp_dp_l"])) for r in dfp} == {want}
    assert {r["levels_source"] for r in dfp} == {"colour fit; sound fit"}
    # the page's resolveSet against the converter's resolve_set, stimulus by stimulus, and the sound file that was played
    sets = {(st["block"], st["set"]): st for st in COND["dfp"]["sets"]}
    lv = dict(de_h=want[0], de_l=want[1], dp_h=want[2], dp_l=want[3])
    for r in dfp:
        st = sets[(int(r["block"]), int(r["set"]))]
        R = C.resolve_set(st, COND["dfp"]["de_grid"], lv)
        assert all(r[k] == R[k] for k in C.SET_KEYS)
        q = next(x for x in st["probes"] if x["probe"] == int(r["plan_probe"]))
        assert (r["targetCol"], r["targetAud"]) == (R[q["col_key"]], R[q["snd_key"]])
        assert (r["targetAud"] in (st["audio1_target_file"], st["audio2_target_file"])) == (r["snd_level"] == "A") == (float(r["snd_dprime"]) == 0)
        assert (r["targetCol"] in (st["color1_target"], st["color2_target"])) == (r["col_level"] == "A") == (float(r["col_de"]) == 0)
        assert (r["key"] == "y") == (r["correct"] == ("1" if r["answer_same"] == "1" else "0")) or C.val(r["key"]) is None
    # the converter: the lab's calibration file, the browser's fits in the lab's layout, the main-task file (every row checked against the plan)
    monkeypatch.setattr(C, "ROOT", str(session["tmp"]))
    C.convert(str(session["raw"]), "BT01", force=True)
    out = session["tmp"] / "data"
    calib = json.load(open(out / "BT01_simple_calib_browser.json", encoding="utf-8"))
    assert (calib["colour"]["high"], calib["colour"]["low"], calib["audio"]["extra"]["dprime_high"]) == (want[0], want[1], want[2])
    assert calib["info"]["screening"] == dict(native_english="1", wired_headphones="1", night_light_off="1") and calib["info"]["display"]["style_changed"] == "0"
    main = list(csv.DictReader(open(out / "BT01_simple_main_online.csv", encoding="utf-8")))
    assert len(main) == 32 and list(main[0]) == C.MAIN_COLS
    assert len(list(csv.DictReader(open(out / "BT01_simple_calib_trials.csv", encoding="utf-8")))) == 28


def test_without_usable_trials_the_page_says_so_and_part_3_still_runs(tmp_path, monkeypatch):
    raw, rows = run_page(tmp_path, "maxtrials=1&maxsets=1&skipcheck=1&order_seed=3&speed=8&levels=41.7,18.6,3.3,1.2")
    fits = [r for r in rows if r["task"] == "sft_fit"]
    prov = COND["levels_provisional"]
    assert [(r["dim"], float(r["high"]), float(r["low"])) for r in fits] == [("colour", prov["de_h"], prov["de_l"]), ("audio", prov["dp_h"], prov["dp_l"])]
    assert all(r["source"].startswith("provisional: too few usable trials") and C.val(r["in_range"]) is None for r in fits)
    dfp = [r for r in rows if r["task"] == "sft_dfp"]
    assert len(dfp) == 32 and {r["levels_source"] for r in dfp} == {"test: levels given in the link"} and {r["dfp_de_h"] for r in dfp} == {"41.7"}
    assert all(r["night_light_off"] == "1" and r["test_speed"] == "8" and r["test_levels"] == "41.7/18.6/3.3/1.2" for r in rows if r["task"] == "sft_dfp")
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    C.convert(str(raw), "BT02", force=True)                                  # every part-3 row is what the plan gives for 41.7 / 18.6 / 3.3 / 1.2


def test_the_calibration_project_ends_after_the_two_fits(session, tmp_path, monkeypatch):
    """online/sft_calib/, the adaptive procedure only: the same link gives the same trials in the same order, the driver
    gives the same answers, so both fits are the first session's to the last bit. No part 3, and the converter writes
    the calibration file and the fits, not a main-task file."""
    raw, rows = run_page(tmp_path, FIRST, project="sft_calib")
    assert {r["design"] for r in rows} == {"sft_calib"} and {r["design"] for r in session["rows"]} == {"sft_main"}
    assert not [r for r in rows if r["task"] == "sft_dfp"]
    cal = lambda rr: [(r["phase"], r["dim"], r["row"], r["key"], r["correct"]) for r in rr if r["task"] == "sft_calib"]      # noqa: E731
    assert cal(rows) == cal(session["rows"]) and len(cal(rows)) == 56
    fit = lambda rr: [(r["dim"], r["n_used"], r["source"]) for r in rr if r["task"] == "sft_fit"]                           # noqa: E731
    assert fit(rows) == fit(session["rows"]) and [f[0] for f in fit(rows)] == ["colour", "audio"]
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    C.convert(str(raw), "BT03", force=True)
    assert sorted(os.listdir(tmp_path / "data")) == ["BT03_simple_calib_browser.json", "BT03_simple_calib_trials.csv"]
    assert json.load(open(tmp_path / "data" / "BT03_simple_calib_browser.json", encoding="utf-8"))["info"]["design"] == "sft_calib"


# ---- plan version 6: full screen, zoom, an upload after every probe, Prolific ----
def test_every_session_goes_through_the_full_screen_gate(session):
    rows = session["rows"]
    tasks = [r["task"] for r in rows if r["task"]]
    assert tasks[:4] == ["fsgate", "screen", "screen", "screen"]            # the gate comes before the three questions
    probes = [r for r in rows if r["task"] in ("sft_calib", "sft_dfp")]
    assert all(r["fullscreen"] == "1" and r["void"] == "" and r["fs_exits"] == "0" and r["zoom_events"] == "0" and float(r["zoom_seen"]) == 1 for r in probes)
    assert {r["fs_gate_clicks"] for r in rows} == {"1"} and {r["prolific_pid"] for r in rows} == {""}
    assert all(r["save_ok"] == "0" and r["save_fail"] == "0" for r in probes)   # no Pavlovia here: nothing is sent trial by trial
    assert not [r for r in rows if r["task"] == "sft_fit" and r["n_void"] != "0"]


def test_a_trial_during_which_full_screen_or_zoom_is_lost_is_void(tmp_path, monkeypatch):
    # probes 1-6 are the colour warm-up and calibration (3 + 3), 7-12 the sound's, then one practice set and one set of part 3
    raw, rows = run_page(tmp_path, "maxtrials=3&maxsets=1&skipcheck=1&order_seed=5&speed=8", opt=dict(fsexit=[2, 5], zoom=[10], fsexit_study=[2]))
    probes = [r for r in rows if r["task"] in ("sft_calib", "sft_dfp")]
    assert len(probes) == 12 + 32
    assert [(i + 1, r["void"]) for i, r in enumerate(probes[:12]) if r["void"]] == [(2, "fullscreen"), (5, "fullscreen"), (10, "zoom")]
    last = probes[-1]
    assert (last["fs_exits"], last["zoom_events"]) == ("3", "1") and all(r["fullscreen"] == "1" for r in probes)   # every probe ended back in full screen
    fits = {r["dim"]: r for r in rows if r["task"] == "sft_fit"}
    assert (fits["colour"]["n_void"], fits["audio"]["n_void"]) == ("1", "1")           # probes 5 and 10 are calibration trials; 2 is warm-up
    for dim, f in fits.items():
        cal = [r for r in probes if r["task"] == "sft_calib" and r["phase"] == "calib" and r["dim"] == dim]
        use = [r for r in cal if not r["void"] and r["other"] == "T" and r["is_match"] == "0" and C.val(r["key"]) is not None]
        assert int(f["n_used"]) == len(use)
    # the study of the second set (block 1) was interrupted: all 16 of its probes are void, none of the practice set's
    dfp = [r for r in probes if r["task"] == "sft_dfp"]
    assert {(r["block"], r["void"], r["void_study"]) for r in dfp} == {("0", "", "0"), ("1", "fullscreen", "1")}
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    C.convert(str(raw), "BT04", force=True)
    cal = list(csv.DictReader(open(tmp_path / "data" / "BT04_simple_calib_trials.csv", encoding="utf-8")))
    assert list(cal[0]) == C.COLS and sorted(r["void"] for r in cal if r["void"]) == ["fullscreen", "zoom"]
    main = list(csv.DictReader(open(tmp_path / "data" / "BT04_simple_main_online.csv", encoding="utf-8")))
    assert sum(r["void"] == "fullscreen" and r["void_study"] == "1" for r in main) == 16


def test_every_probe_is_uploaded_and_a_prolific_participant_is_sent_back(tmp_path, monkeypatch):
    raw, rows = run_page(tmp_path, "maxtrials=3&skipcheck=1&order_seed=5&speed=8", project="sft_calib", opt=dict(pavlovia="running", prolific="C1TEST99", failuploads=[2]))
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert (up["opened"], up["closed"]) == (1, True)
    trials = [u for u in up["uploads"] if u["key"].endswith("_trials.csv")]
    final = [u for u in up["uploads"] if not u["key"].endswith("_trials.csv")]
    assert len(trials) == 12 + 2 and len({u["key"] for u in trials}) == 1         # 12 probes + the two fits, one name
    assert [u["refused"] for u in trials] == [False, True] + [False] * 12 and [u["rows"] for u in trials] == sorted(u["rows"] for u in trials)
    assert len(final) == 1 and up["uploads"][-1] is final[0] and final[0]["key"].startswith(f"sft_calib_{rows[0]['participant']}_SESSION_")
    # the last per-trial upload holds every row that has a task, the complete file every row
    part = list(csv.DictReader(open(str(raw).replace(".csv", "_trials.csv"), encoding="utf-8-sig")))
    assert [r["task"] for r in part] == [r["task"] for r in rows if r["task"] and r["task"] != "saving"] and len(part) < len(rows) / 4
    assert [r["save_ok"] + "/" + r["save_fail"] for r in part if r["task"] == "sft_calib"][-1] == "11/1"
    assert {(r["prolific_pid"], r["prolific_study_id"], r["prolific_session_id"]) for r in rows} == {("5f0000000000000000000abc", "6a0000000000000000000def", "0x1234567890abcdef")}
    pro = json.load(open(str(raw) + ".prolific.json", encoding="utf-8"))
    assert pro["url"] == "https://app.prolific.com/submissions/complete?cc=C1TEST99" and pro["asked"] == 0     # after the data were saved, without "leave this page?"
    # the per-trial file converts like a complete one (a session that stopped half-way leaves only this)
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    C.convert(str(raw).replace(".csv", "_trials.csv"), "BT05", force=True)
    info = json.load(open(tmp_path / "data" / "BT05_simple_calib_browser.json", encoding="utf-8"))["info"]
    assert info["prolific"]["prolific_pid"] == "5f0000000000000000000abc" and info["design"] == "sft_calib"


def test_a_pilot_run_sends_nothing_trial_by_trial_and_a_plan_without_a_code_sends_nobody_anywhere(tmp_path):
    raw, rows = run_page(tmp_path, "maxtrials=1&skipcheck=1&order_seed=5&speed=8", project="sft_calib", opt=dict(pavlovia="pilot", prolific=True))
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    assert up["uploads"] == [] and up["download"] and len([r for r in rows if r["task"] == "sft_calib"]) == 4
    pro = json.load(open(str(raw) + ".prolific.json", encoding="utf-8"))
    assert COND["prolific"]["completion_code"] == "" and pro["url"] is None and "Your Prolific ID has been recorded" in pro["end_text"]


def test_a_prolific_participant_who_answers_no_is_told_to_return_the_submission(tmp_path):
    raw = tmp_path / "session.csv"
    r = subprocess.run(["node", os.path.join(ROOT, "online", "sft_calib_browser_test.js"), str(raw), "maxtrials=1&skipcheck=1&speed=8", "--dir=sft_calib",
                        "--opt=" + json.dumps(dict(prolific="C1TEST99", answer_no="night_light_off"))], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "page errors: 0" in r.stdout, r.stdout + r.stderr
    rows = list(csv.DictReader(open(raw, encoding="utf-8-sig")))
    assert not [x for x in rows if x["task"] == "sft_calib"] and [x["question"] for x in rows if x["task"] == "screen"] == ["native_english", "wired_headphones", "night_light_off"]
    pro = json.load(open(str(raw) + ".prolific.json", encoding="utf-8"))
    assert pro["url"] is None and "return your submission" in pro["end_text"] and "switch the filter off" in pro["end_text"]
