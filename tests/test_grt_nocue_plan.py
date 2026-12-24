"""online/grt_nocue/: the plan is what GRTv3_nocue_EN.py says now, the shared page files are grt_calib's, and building
this project leaves grt_calib's build untouched.

The no-cue project (DECISIONS 46) is built by online/make_grt_calib_stimuli.py run with this project's values
(online/make_grt_nocue_stimuli.py, `configured()`), so what is checked here is what is this project's own: the values
that are set, the entries that are taken out of the plan, the copies, and that the values are put back.
"""
import filecmp
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "online"))
import check_pavlovia_deploy as D  # noqa: E402
import make_grt_calib_stimuli as G  # noqa: E402
import make_grt_nocue_stimuli as N  # noqa: E402

OUT = os.path.join(ROOT, "online", "grt_nocue")
COND = json.load(open(os.path.join(OUT, "conditions.json"), encoding="utf-8"))
CALIB = json.load(open(os.path.join(ROOT, "online", "grt_calib", "conditions.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def static():
    with N.configured():
        return G.plan_static(G.lab_namespace(colour=True, mask=False, psi=True))


def test_plan_is_what_the_no_cue_lab_program_says_now(static):
    """Every entry the build reads from GRTv3_nocue_EN.py, recomputed. If the lab program changed, re-run the generator."""
    assert (COND["design"], COND["version"], COND["built"], COND["procedure"]) == ("grt_nocue", N.VERSION, N.BUILT, "no_cue")
    for key, val in static.items():
        assert COND[key] == json.loads(json.dumps(val)), key
    assert sorted(COND["built_from"])[0] == "AGRT.py" and "GRTv3_nocue_EN.py" in COND["built_from"] and "GRTv3_ada_EN.py" not in COND["built_from"]
    assert COND["built_from"]["GRTv3_nocue_EN.py"] == G.sha256(os.path.join(ROOT, "GRTv3_nocue_EN.py"))


def test_there_is_no_cue_and_there_are_no_options_in_the_plan():
    assert "cue_frame" not in COND["timing"] and "cue_item" not in COND["timing"]
    assert not {"gap", "box", "label_height", "cue_frame_line", "keys_image"} & set(COND["geometry"])
    assert COND["images"] == {} and "img" not in COND["bundle_groups"]
    sq = COND["geometry"]["square"]
    # the frames are the studied squares' size, a click counts inside the frame, and the feedback frame is that frame
    assert COND["mouse"]["hit"] == [sq, sq] == COND["geometry"]["fb_frame"] and COND["geometry"]["frame_line"] > 0
    # the probe is first seen on the response screen: no "start moving within ..." reminder
    assert COND["mouse"]["init_limit"] is None
    t = COND["text"]
    assert t["fb_framed"] == "The correct corner is framed." and "corner where this item appeared before" in t["instructions"]
    assert "four options" not in t["instructions"] and "option" not in t["fb_hold"] + t["fb_drag"]
    assert f"You have {COND['timing']['resp_limit']:g} seconds to answer" in t["instructions"] and "speed is not important" not in t["instructions"]
    assert COND["prolific"] == {"completion_code": ""}                       # never invented: empty until the researcher gives one


def test_what_is_not_about_the_cue_is_what_grt_calib_has():
    """Same calibration: the Psi set-up, the colours, the study timing, the display rules. (The sounds are this
    project's own samples: the seeds carry the design's name.)"""
    for key in ("psi", "colour", "display", "save", "practice"):
        assert COND[key] == CALIB[key], key
    for key in ("fix_dur", "start", "dur", "mask_dur", "resp_limit", "feedback", "feedback_blank"):
        assert COND["timing"][key] == CALIB["timing"][key], key
    for key in ("ecc", "pos", "names", "square", "fixation", "mask_size", "mask_tex_n", "px_per_deg_lab"):
        assert COND["geometry"][key] == CALIB["geometry"][key], key
    assert COND["sound"]["n_per_level"] == CALIB["sound"]["n_per_level"] and len(COND["sound"]["levels"]) == len(CALIB["sound"]["levels"])
    assert [lv["db"] for lv in COND["sound"]["levels"]] == [lv["db"] for lv in CALIB["sound"]["levels"]]
    assert COND["sound"]["levels"][0]["hi"][0]["seed"] != CALIB["sound"]["levels"][0]["hi"][0]["seed"]


def test_the_shared_page_files_are_copies_of_grt_calibs():
    for rel in N.COPIED:
        assert filecmp.cmp(os.path.join(OUT, rel), os.path.join(ROOT, "online", "grt_calib", rel), shallow=False), rel
    assert "experiment.js" not in N.COPIED
    assert not filecmp.cmp(os.path.join(OUT, "experiment.js"), os.path.join(ROOT, "online", "grt_calib", "experiment.js"), shallow=False)


def test_building_this_project_leaves_the_original_build_as_it_was():
    before = {k: getattr(G, k) for k in ("OUT", "STIM", "LAB_SCRIPT", "DESIGN", "VERSION", "BUILT", "IMAGES", "FB_FRAMED", "CONSTANTS", "adapt_text", "plan_static", "timeline_figure")}
    with N.configured():
        assert G.DESIGN == "grt_nocue" and G.LAB_SCRIPT.endswith("GRTv3_nocue_EN.py") and G.OUT.endswith("grt_nocue")
    assert {k: getattr(G, k) for k in before} == before
    assert G.DESIGN == "grt_calib" and G.LAB_SCRIPT.endswith("GRTv3_ada_EN.py") and G.OUT.endswith("grt_calib")


def test_bundles_and_manifest_hold_exactly_the_plan():
    names = sorted(f for g in COND["bundle_groups"].values() for f in g)
    packed = []
    for g in COND["bundle_groups"]:
        packed += list(json.load(open(os.path.join(OUT, "bundles", f"stim_{g}.json"), encoding="utf-8")))
    assert sorted(packed) == names
    wanted = [s["file"] for lv in COND["sound"]["levels"] for k in ("hi", "lo") for s in lv[k]] + [s["file"] for s in COND["sound"]["fixed"]["samples"]] \
        + [m["file"] for m in COND["sound"]["mask"]["samples"]] + [f for t in COND["headphone_check"] for f in t["files"]]
    assert sorted(wanted) == names
    assert D.check_local("grt_nocue") == []
    files = D.upload_list("grt_nocue")
    assert set(D.read_manifest("grt_nocue")) == set(files) and "psi.js" in files and "experiment.js" in files
