"""online/grt_calib/: the plan the page runs on is the lab program's calibration, and its sounds can be rebuilt.

conditions.json is generated from GRTv3_ada_EN.py (online/make_grt_calib_stimuli.py reads the program's own values
with ast). These tests fail when the lab program, the mixer or the plan have moved apart:
  - the generated values are recomputed from the lab program as it is now and compared with the file;
  - the lines of the lab program that experiment.js ports by hand (trial logic, scoring, timing written by Builder)
    must still be there, word for word;
  - sounds and masks are rebuilt from the logged dB + seed and compared byte for byte with what is in the bundles;
  - the bundles and the manifest hold exactly the plan's files.
After a deliberate change of the lab program: re-run the generator, pack_stimuli.py grt_calib, and
check_pavlovia_deploy.py --pilot grt_calib --write-manifest; if a "ported by hand" line changed, experiment.js first.
"""
import base64
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "online"))
sys.path.insert(0, ROOT)
import check_pavlovia_deploy as D  # noqa: E402
import make_grt_calib_stimuli as G  # noqa: E402

DIR = os.path.join(ROOT, "online", "grt_calib")
COND = json.load(open(os.path.join(DIR, "conditions.json"), encoding="utf-8"))
LAB = open(G.LAB_SCRIPT, encoding="utf-8").read()


@pytest.fixture(scope="module")
def ns():
    return G.lab_namespace(colour=True, mask=True, psi=True)


def bundle_bytes(name):
    group = next(g for g, files in COND["bundle_groups"].items() if name in files)
    with open(os.path.join(DIR, "bundles", f"stim_{group}.json"), encoding="utf-8") as f:
        return base64.b64decode(json.load(f)[name])


def all_samples():
    S = COND["sound"]
    return [s for lv in S["levels"] for key in ("hi", "lo") for s in lv[key]] + S["fixed"]["samples"]


def test_plan_is_what_the_lab_program_says_now(ns):
    static = json.loads(json.dumps(G.plan_static(ns)))
    for key, value in static.items():
        assert COND[key] == value, f"conditions.json['{key}'] is not what GRTv3_ada_EN.py gives now: re-run online/make_grt_calib_stimuli.py"
    C = COND["constants"]
    assert (C["N_ADAPT_COL"], C["N_ADAPT_SND"], C["LAPSE"], C["OVERALL_ACC"], C["ADAPT_FIX_SNR"]) == (72, 72, 0.08, 0.64, 12.0)
    assert COND["timing"] == dict(fix_dur=0.3, start=[0.3, 1.3, 2.3, 3.3], dur=1.0, mask_dur=0.3, cue_frame=1.0, cue_item=1.0, resp_limit=3.0, feedback=1.5, feedback_blank=0.3)
    assert G.RESP_LIMIT_S == 3.0 and "3 seconds to answer" in COND["text"]["instructions"] and "speed is not important" not in COND["text"]["instructions"]
    assert "wired headphones" in COND["text"]["welcome"] and "first language is English" in COND["text"]["welcome"]
    # version 3: the answer is given with the mouse. The wording is the lab's own (its MOUSE_INSTRUCTION) as it stands:
    # since 2026-12-17 the lab holds a start circle and drags to the option too.
    import mouse_measures
    instr = COND["text"]["instructions"]
    assert COND["version"] == 7 and COND["prolific"] == dict(completion_code="") and C["RESPONSE_MODE"] == "mouse" and "a mouse" in COND["text"]["welcome"]
    assert ns["MOUSE_INSTRUCTION"] in instr                                                   # character for character
    assert "press the left mouse button on it and keep it pressed" in instr                 # the start circle is held ...
    assert "Keep the button pressed and move the pointer onto the option" in instr and "click that option once with the left mouse button to confirm" in instr   # ... dragged, let go, confirmed
    assert "pressing the key" not in instr and "i = upper left" not in instr and "the mouse pointer appears in the middle" not in instr
    assert "Start moving as soon as the options appear" in instr and "above it" in instr
    assert COND["mouse"] == dict(start_radius=ns["MOUSE_START_RADIUS"], hit=[7.0, 9.5], init_dist=mouse_measures.INIT_DIST, init_limit=1.0, min_interval_ms=4,
                                 hold_hint_after_ms=3000)
    assert COND["mouse"]["hit"] == COND["geometry"]["fb_frame"]               # a click counts inside the frame the feedback draws
    assert COND["text"]["fb_init_late"] == C["MOUSE_LATE_TEXT"] and list(COND["images"]) == ["box"]
    T = COND["text"]
    assert (T["fb_hold"], T["fb_drag"], T["hold_hint"], T["practice_done"]) == (ns["MOUSE_HOLD_TEXT"], ns["MOUSE_DRAG_TEXT"], ns["MOUSE_HOLD_HINT"], ns["MOUSE_PRACTICE_DONE"])
    # version 4: practice for the mouse (the lab's number, at the two ends of the colour grid), full screen and zoom, per-trial uploads
    assert COND["practice"] == dict(n=ns["N_MOUSE_PRACTICE"], k_lo=0, k_hi=99) and ns["N_MOUSE_PRACTICE"] == 6 and "The first six trials are practice" in instr
    x = COND["psi"]["colour"]["x"]
    assert x[0] == -x[99] == -max(abs(v) for v in x) and COND["colour"]["lo_hex"][0] == COND["colour"]["lo_hex"][99] != COND["colour"]["hi_hex"][0]
    assert COND["display"] == dict(require_fullscreen=True, zoom_tolerance=0.02, poll_ms=400) and COND["save"] == dict(every_trial=True)
    assert "Ctrl and 0" in T["fs_gate"] and "full screen" in T["fs_gate"] and "Ctrl and 0" in T["zoom_lost"] and "full screen" in T["fs_lost"]


@pytest.mark.parametrize("line", [
    # study: which bit follows the sign of Psi's value, and what the two levels are (experiment.js prepareTrial)
    "adapt_x = float(agrt._psi1.nextIntensity)", "COLOUR_ARC = [-abs(adapt_x), abs(adapt_x)]", "_cb = 1 if adapt_x > 0 else 0",
    "adapt_x = float(agrt._psi2.nextIntensity)", "AUDIO_HI, AUDIO_LO = abs(adapt_x), -abs(adapt_x)", "_sb = 0 if adapt_x > 0 else 1",
    "target_item = _cb + 2 * _sb", "SNR_LEVELS = [AUDIO_HI, AUDIO_LO]",
    "itemColhex = [COLOUR_HEX[0], COLOUR_HEX[1], COLOUR_HEX[0], COLOUR_HEX[1]]",
    "quad_content = [int(x) for x in rng.permutation(4)]", "target_quad  = quad_content.index(target_item)",
    "time_perm[_i], time_perm[target_quad] = time_perm[target_quad], time_perm[_i]",
    "return [(1, None, 0, int(_sp[i])) for i in rng.permutation(n)]",
    # cue and options
    "cued_item = target_item ^ relation", "cue_color = itemColhex[target_item]", "cue_audi  = snd.make(SNR_LEVELS[ITEM_SNR[target_item]], tag='probe')",
    "TXT         = [SND_LABELS[0] if SNR_LEVELS[ITEM_SNR[i]] > 0 else SND_LABELS[1]", "UR_item, UL_item, BL_item, BR_item = opt_perm",
    "POS_TXT = [(x, y + GAP/2) for x, y in POS]", "POS_COL = [(x, y - GAP/2) for x, y in POS]",
    # scoring, Psi update, feedback
    "elif chosen_item == target_item:", "elif chosen_item == cued_item:",
    "err_rel = None if (chosen_item is None or outcome == 'correct') else (chosen_item ^ target_item)",
    "if is_adapt and chosen_item is not None:", "adapt_resp = chosen_item & 1", "agrt._psi1.update(adapt_resp)",
    "adapt_resp = 1 if (chosen_item >> 1) == 0 else 0", "agrt._psi2.update(adapt_resp)",
    "adapt_corr = int(adapt_resp == int(adapt_x > 0))", "outcome    = 'correct' if adapt_corr else 'other'",
    "_fb_ok = lambda _i: (_i & 1) == (target_item & 1)", "_fb_ok = lambda _i: (_i >> 1) == (target_item >> 1)",
    "for _st in (vUL, vUR, vBL, vBR, UL, UR, BL, BR):", "core.wait(FEEDBACK_SEC)", "core.wait(0.3)",
    "AUDIO_HI, AUDIO_LO = _s_hi, _s_lo",
    # timing and display that Builder wrote as code, not as constants
    "if tThisFlipGlobal > Cue.tStartRefresh + 1.0-frameTolerance:", "if targetC.status == NOT_STARTED and tThisFlip >= 1-frameTolerance:",
    "if targetAudi.status == NOT_STARTED and tThisFlip >= 1-frameTolerance:", "while continueRoutine and routineTimer.getTime() < 2.0:",
    "theseKeys = key_resp_2.getKeys(keyList=['i','o','k','l'], ignoreKeys=[\"escape\"], waitRelease=False)",
    "monitor='testMonitor', color=[0,0,0], colorSpace='rgb',", "_mk.setTex(_mrng.uniform(-1.0, 1.0, (MASK_TEX_N, MASK_TEX_N)))",
])
def test_the_lab_program_still_has_the_lines_the_page_ports_by_hand(line):
    assert line in LAB, "GRTv3_ada_EN.py changed here: bring online/grt_calib/experiment.js in line, then update this list"


def test_every_grid_point_has_its_two_levels_and_six_samples():
    x = COND["psi"]["sound"]["x"]; levels = COND["sound"]["levels"]; half = len(x) // 2
    assert len(x) == 100 and len(levels) == 50 and COND["sound"]["n_per_level"] == 3
    for k, xv in enumerate(x):
        lv = levels[k - half if k >= half else half - 1 - k]              # the page's levelOf()
        assert abs(lv["db"] - abs(xv)) < 1e-12
        assert all(s["db"] == lv["db"] for s in lv["hi"]) and all(s["db"] == -lv["db"] for s in lv["lo"])
        # two studied items and the cue item can sit at one signed level; six = two consecutive visits without a repeat
        assert len(lv["hi"]) == len(lv["lo"]) == 3          # the page draws up to three of a level per trial, without replacement
    assert len(COND["sound"]["fixed"]["samples"]) >= 5 and all(s["db"] == COND["constants"]["ADAPT_FIX_SNR"] for s in COND["sound"]["fixed"]["samples"])
    seeds = [s["seed"] for s in all_samples()] + [m["seed"] for m in COND["sound"]["mask"]["samples"]]
    assert all(isinstance(s, str) for s in seeds) and len(set(seeds)) == len(seeds)      # strings (63 bits do not survive a JS number), and no noise sample twice
    assert max(abs(s["realised_db"] - s["db"]) for s in all_samples()) < 1e-6 and all(s["peak_scale"] == 1.0 for s in all_samples())


def test_bundles_and_manifest_hold_exactly_the_plan():
    planned = sorted(s["file"] for s in all_samples()) + sorted(m["file"] for m in COND["sound"]["mask"]["samples"])
    planned += [f for t in COND["headphone_check"] for f in t["files"]] + list(COND["images"].values())
    packed = [f for files in COND["bundle_groups"].values() for f in files]
    assert sorted(packed) == sorted(planned) and len(set(packed)) == len(packed)
    for g, files in COND["bundle_groups"].items():
        with open(os.path.join(DIR, "bundles", f"stim_{g}.json"), encoding="utf-8") as f:
            assert sorted(json.load(f)) == sorted(files)
        assert os.path.getsize(os.path.join(DIR, "bundles", f"stim_{g}.json")) < 10e6      # GitLab's web upload limit (pack_stimuli.py)
    files = D.upload_list("grt_calib")
    assert D.check_local("grt_calib") == [], "rewrite with: python online/check_pavlovia_deploy.py --pilot grt_calib --write-manifest"
    assert "psi.js" in files and len(files) == 9 + len(COND["bundle_groups"]) and set(D.read_manifest("grt_calib")) == set(files)


def test_sounds_rebuild_bit_for_bit_from_db_and_seed(tmp_path):
    import snr_audio
    from snr_runtime import SNRStimulus
    S = COND["sound"]
    picks = [S["levels"][0]["hi"][0], S["levels"][0]["lo"][2], S["levels"][23]["lo"][1], S["levels"][49]["hi"][2], S["levels"][49]["lo"][0],
             S["fixed"]["samples"][0], S["fixed"]["samples"][-1]]
    for s in picks:
        sr, y = SNRStimulus.rebuild(int(s["seed"]), s["db"], token=S["token"])
        path = tmp_path / s["file"]
        snr_audio.write_wav(str(path), sr, y)
        assert path.read_bytes() == bundle_bytes(s["file"]), s["file"]


def test_masks_rebuild_bit_for_bit_with_the_lab_programs_own_function(ns, tmp_path):
    M = COND["sound"]["mask"]
    assert M["ref_rms"] == float(ns["MASK_REF_RMS"]) and M["sr"] == int(ns["MASK_SR"])
    for m in (M["samples"][0], M["samples"][-1]):
        path = tmp_path / m["file"]
        db, rms, scale = G.mask_file(ns, int(m["seed"]), str(path))
        assert (db, rms, scale) == (m["db"], m["rms"], m["scale"]) and path.read_bytes() == bundle_bytes(m["file"])
        assert abs(len(path.read_bytes()) - 44 - 2 * round(COND["timing"]["mask_dur"] * M["sr"])) == 0       # 0.3 s of 16-bit mono


def test_pictures_are_the_labs():
    for f in COND["images"].values():
        with open(os.path.join(ROOT, "stimuli", f), "rb") as fh:
            assert fh.read() == bundle_bytes(f)
