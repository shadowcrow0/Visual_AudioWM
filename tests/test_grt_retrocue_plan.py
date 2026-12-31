"""online/grt_retrocue/: the plan is what GRTv3_retrocue_EN.py says now, its own sounds (pulsing levels, cue noises)
are what the lab's mixer makes from the recorded seeds, the shared page files are grt_calib's, and building this
project leaves the two other builds untouched.

The retro-cue project (DECISIONS 55) is built by online/make_grt_calib_stimuli.py run with this project's values
(online/make_grt_retrocue_stimuli.py, `configured()`).
"""
import base64
import filecmp
import io
import json
import os
import sys
import wave

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "online"))
sys.path.insert(0, ROOT)
import check_pavlovia_deploy as D  # noqa: E402
import make_grt_calib_stimuli as G  # noqa: E402
import make_grt_retrocue_stimuli as R  # noqa: E402
import snr_audio  # noqa: E402
from snr_runtime import SNRStimulus  # noqa: E402

OUT = os.path.join(ROOT, "online", "grt_retrocue")
COND = json.load(open(os.path.join(OUT, "conditions.json"), encoding="utf-8"))
NOCUE = json.load(open(os.path.join(ROOT, "online", "grt_nocue", "conditions.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def lab():
    with R.configured():
        ns = G.lab_namespace(colour=True, mask=False, psi=True)
        return ns, G.plan_static(ns)


def _wav(group, name):
    b = json.load(open(os.path.join(OUT, "bundles", f"stim_{group}.json"), encoding="utf-8"))[name]
    with wave.open(io.BytesIO(base64.b64decode(b))) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32767.0


def test_plan_is_what_the_retro_cue_lab_program_says_now(lab):
    """Every entry the build reads from GRTv3_retrocue_EN.py, recomputed. If the lab program changed, re-run the generator."""
    ns, static = lab
    assert (COND["design"], COND["version"], COND["built"], COND["procedure"]) == ("grt_retrocue", R.VERSION, R.BUILT, "retro_cue")
    for key, val in static.items():
        assert COND[key] == json.loads(json.dumps(val)), key
    assert "GRTv3_retrocue_EN.py" in COND["built_from"] and not {"GRTv3_ada_EN.py", "GRTv3_nocue_EN.py"} & set(COND["built_from"])
    assert COND["built_from"]["GRTv3_retrocue_EN.py"] == G.sha256(os.path.join(ROOT, "GRTv3_retrocue_EN.py"))
    for name in ("snr_audio.py", "snr_runtime.py"):
        assert COND["built_from"][name] == G.sha256(os.path.join(ROOT, name)), name


def test_the_design_of_the_retro_cue_program_is_in_the_plan(lab):
    ns, _ = lab
    C, T, GEO = COND["constants"], COND["timing"], COND["geometry"]
    for k in R.OWN_CONSTANTS:
        assert C[k] == json.loads(json.dumps(ns[k])), k
    assert C["CUE_MIX"] == {"valid": 2, "invalid": 1, "none": 1} and C["SHAPES"] == ["square", "circle"] and C["NOISE_KINDS"] == ["steady", "pulsing"]
    assert (C["PROBE_FORM"], C["PREMAIN_PROBE_FORM"]) == ("as_studied", "neutral")
    assert (T["cue_dur"], T["cue_gap"]) == (C["CUE_DUR"], C["CUE_GAP"]) == (1.0, 0.0) and "cue_frame" not in T and "cue_item" not in T
    # the cue's square is the studied square; a circle is as wide as a square; the grey is lighter than the background
    assert GEO["circle_radius"] * 2 == GEO["square"] and GEO["diamond_side"] == C["PROBE_DIAMOND_SIDE"] and GEO["cue_grey"] == "#bfbfbf" != GEO["background"]
    m = COND["main"]
    assert m == dict(blocks=R.ONLINE_MAIN_BLOCKS, lab_blocks=4, block_size=144, n_per_cell=36, per_cell={"valid": 18, "invalid": 9, "none": 9})
    assert COND["practice_wm"] == {"n": C["N_PRACTICE"]} == {"n": 15}
    assert COND["prolific"] == {"completion_code": ""}                       # never invented: empty until the researcher gives one
    assert COND["images"] == {} and COND["mouse"]["init_limit"] is None


def test_the_texts_are_the_lab_programs_with_the_online_sentences(lab):
    t = COND["text"]; src = open(os.path.join(ROOT, "GRTv3_retrocue_EN.py"), encoding="utf-8").read()
    for said in ("a hint may appear in the middle of the screen: a grey shape together with a short noise", "but not always, and on some trials there is no hint",
                 "Each one is a square or a circle", "either steady or pulsing", "The hint is given only in the practice and in the main experiment, not during calibration."):
        assert said in t["instructions"] and said in src, said
    assert f"You have {COND['timing']['resp_limit']:g} seconds to answer" in t["instructions"] and "speed is not important" not in t["instructions"]
    assert f"then the main experiment in four blocks of 144 trials" in t["instructions"]
    assert f"about {R.session_minutes(dict(COND['constants'], START=COND['timing']['start'], DUR=COND['timing']['dur']))} minutes" in t["welcome"]
    assert t["rest_after_sound"].startswith("Part 2 (sound calibration) finished.") and "a hint (a grey shape and a short noise) may come before the question" in t["rest_after_sound"]
    assert "practice of 15 trials" in t["rest_after_sound"]
    assert t["practice_wm_done"] == ("Practice finished.\n\nYou got {correct} of 15 correct ({pct}%).\n\nThe main experiment starts next. There is no more feedback. "
                                     "It is divided into 4 blocks with a rest after each one.\n\nPress the space bar to begin.")
    assert "experimenter" not in t["practice_wm_done"] and "tell the experimenter now" in src           # said in the lab only
    assert t["block_done"].startswith("Block {done} of 4 finished.") and "all the shapes have the same colour" in t["rest_after_colour"]
    assert t["fb_framed"] == "The correct corner is framed."


def test_what_is_not_about_the_cue_is_what_grt_nocue_has():
    """Same calibration and the same response screen: the Psi set-up, the calibration colours, the study timing, the
    display rules, the mouse. (The sounds are this project's own samples: the seeds carry the design's name.)"""
    for key in ("psi", "display", "save", "practice", "mouse"):
        assert COND[key] == NOCUE[key], key
    assert {k: v for k, v in COND["colour"].items() if k != "lut_hex"} == NOCUE["colour"]
    for key in NOCUE["timing"]:
        assert COND["timing"][key] == NOCUE["timing"][key], key
    for key in NOCUE["geometry"]:
        assert COND["geometry"][key] == NOCUE["geometry"][key], key
    assert [lv["db"] for lv in COND["sound"]["levels"]] == [lv["db"] for lv in NOCUE["sound"]["levels"]]
    assert COND["sound"]["levels"][0]["hi"][0]["seed"] != NOCUE["sound"]["levels"][0]["hi"][0]["seed"]


def test_the_colour_table_gives_the_lab_programs_colour_for_any_arc(lab):
    """experiment.js: colourFor(arc) = lut_hex[round((arc - arc_min) / step)], clipped. The lab: the entry nearest to arc."""
    ns, _ = lab
    lut, hexes = COND["colour"]["lut"], COND["colour"]["lut_hex"]
    assert hexes == list(ns["_LUT_HEX"]) and len(hexes) == 5001
    rng = np.random.default_rng(3)
    lo, hi = COND["colour"]["arc_range"]                                                # the two ends of the lab's table: what the final levels are clipped to
    for arc in list(rng.uniform(lo, hi, 400)) + [lo, hi, 0.0]:
        i = min(len(hexes) - 1, max(0, int(np.floor((arc - lut["arc_min"]) / lut["step"] + 0.5))))      # JavaScript's Math.round
        assert hexes[i] == ns["colour_for"](float(arc)), arc


def test_every_level_exists_in_steady_and_in_pulsing_noise_and_the_files_are_the_lab_mixers():
    S = COND["sound"]
    assert S["kinds"] == ["steady", "pulsing"] and len(S["pulsing"]["levels"]) == len(S["levels"]) == 50
    for lv, pv in zip(S["levels"], S["pulsing"]["levels"]):
        assert pv["j"] == lv["j"]
        for key in ("hi", "lo"):
            assert len(pv[key]) == len(lv[key]) == S["n_per_level"] == 3
            assert [s["db"] for s in pv[key]] == [s["db"] for s in lv[key]] and all(s["kind"] == "pulsing" and s["file"].startswith("ps") for s in pv[key])
            assert not {s["seed"] for s in pv[key]} & {s["seed"] for s in lv[key]}
            assert max(abs(s["realised_db"] - s["db"]) for s in pv[key]) < 1e-6          # the SNR rule is the same for both kinds
    assert len(S["pulsing"]["fixed"]) == R.N_FIXED_PULSING and {s["db"] for s in S["pulsing"]["fixed"]} == {COND["constants"]["ADAPT_FIX_SNR"]}
    # one pulsing and one steady file of one level, rebuilt from the recorded seed by the lab's mixer
    for group, s, kind in (("p4", S["pulsing"]["levels"][22]["lo"][1], "pulsing"), ("s4", S["levels"][22]["lo"][1], "steady")):
        sr, y = _wav(group, s["file"])
        sr2, y2 = SNRStimulus.rebuild(int(s["seed"]), s["db"], token=S["token"], kind=kind)[:2]
        assert sr == sr2 and len(y) == len(y2) and np.abs(y - np.asarray(y2) * s["peak_scale"]).max() < 1.0 / 32767


def test_the_cue_noises_have_no_speech_one_level_and_two_kinds():
    S = COND["sound"]["cue"]
    assert S["dur"] == COND["constants"]["CUE_DUR"] and {k: len(v) for k, v in S["samples"].items()} == {"steady": R.N_CUE, "pulsing": R.N_CUE}
    rms, mod = {}, {}
    for kind in ("steady", "pulsing"):
        s = S["samples"][kind][4]
        sr, y = _wav("cue", s["file"])
        sr2, y2 = snr_audio.noise_alone(kind, S["dur"], np.random.default_rng(int(s["seed"])))
        assert sr == sr2 and len(y) == len(y2) == int(round(S["dur"] * sr)) and np.abs(y - y2).max() < 1.0 / 32767
        rms[kind] = float(np.sqrt(np.mean(y ** 2)))
        env = np.abs(y[int(0.1 * sr):int(0.9 * sr)])                                     # the loudness over time, at the pulse rate
        t = np.arange(len(env)) / sr
        mod[kind] = 2 * abs(np.mean((env - env.mean()) * np.exp(-2j * np.pi * snr_audio.PULSE_HZ * t))) / env.mean()
    assert abs(rms["steady"] - rms["pulsing"]) / rms["steady"] < 0.05                    # loudness does not tell the two kinds apart
    assert mod["pulsing"] > 0.5 > 0.2 > mod["steady"]


def test_the_shared_page_files_are_copies_of_grt_calibs():
    for rel in R.COPIED:
        assert filecmp.cmp(os.path.join(OUT, rel), os.path.join(ROOT, "online", "grt_calib", rel), shallow=False), rel
    assert "experiment.js" not in R.COPIED
    for other in ("grt_calib", "grt_nocue"):
        assert not filecmp.cmp(os.path.join(OUT, "experiment.js"), os.path.join(ROOT, "online", other, "experiment.js"), shallow=False)


def test_building_this_project_leaves_the_original_build_as_it_was():
    keys = ("OUT", "STIM", "LAB_SCRIPT", "DESIGN", "VERSION", "BUILT", "IMAGES", "FB_FRAMED", "CONSTANTS", "adapt_text", "plan_static", "timeline_figure",
            "component_kwargs", "EXTRA_SOUNDS")
    before = {k: getattr(G, k) for k in keys}
    with R.configured():
        assert G.DESIGN == "grt_retrocue" and G.LAB_SCRIPT.endswith("GRTv3_retrocue_EN.py") and G.OUT.endswith("grt_retrocue") and G.EXTRA_SOUNDS is R.extra_sounds
    assert {k: getattr(G, k) for k in keys} == before
    assert G.DESIGN == "grt_calib" and G.LAB_SCRIPT.endswith("GRTv3_ada_EN.py") and G.EXTRA_SOUNDS is None


def test_bundles_and_manifest_hold_exactly_the_plan():
    S = COND["sound"]
    names = sorted(f for g in COND["bundle_groups"].values() for f in g)
    packed = []
    for g in COND["bundle_groups"]:
        packed += list(json.load(open(os.path.join(OUT, "bundles", f"stim_{g}.json"), encoding="utf-8")))
    assert sorted(packed) == names
    wanted = [s["file"] for lvs in (S["levels"], S["pulsing"]["levels"]) for lv in lvs for k in ("hi", "lo") for s in lv[k]] \
        + [s["file"] for s in S["fixed"]["samples"] + S["pulsing"]["fixed"]] + [s["file"] for k in S["kinds"] for s in S["cue"]["samples"][k]] \
        + [m["file"] for m in S["mask"]["samples"]] + [f for t in COND["headphone_check"] for f in t["files"]]
    assert sorted(wanted) == names and len(names) == len(set(names)) == 735
    assert D.check_local("grt_retrocue") == []
    files = D.upload_list("grt_retrocue")
    assert set(D.read_manifest("grt_retrocue")) == set(files) and "psi.js" in files and "experiment.js" in files
