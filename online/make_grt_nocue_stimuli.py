"""Build the ONLINE GRT calibration WITHOUT A CUE (online/grt_nocue/): the two adaptive calibration blocks of
GRTv3_nocue_EN.py (72 colour + 72 sound trials, each a full working-memory trial), every sound pre-mixed.

    python online/make_grt_nocue_stimuli.py              # writes grt_nocue/stim/*, conditions.json, timeline.png, and the copied page files
    python online/pack_stimuli.py grt_nocue              # stim/ -> bundles/
    python online/check_pavlovia_deploy.py --pilot grt_nocue --write-manifest

What this project is (researcher, 2026-12-24, DECISIONS 46): the original procedure is kept as it is (online/grt_calib/,
GRTv3_ada_EN.py) and a second one is added in which there is no cue. After the study list the response screen comes at
once: the probe (the colour of one of the four items on the screen centre, its sound played once) together with four
empty frames at the corners; the participant moves the pointer to the corner WHERE THAT ITEM APPEARED and clicks the
frame there. It is a separate program: its own lab script, its own page (grt_nocue/experiment.js), its own Pavlovia
project and data files.

What is shared with grt_calib, and how:
  * the BUILD is online/make_grt_calib_stimuli.py, run here with this project's values (`configured()` below sets them
    and puts the original ones back): the sounds, the masks, the Psi set-up, the colours and the constants are read out
    of GRTv3_nocue_EN.py by the same code that reads GRTv3_ada_EN.py for grt_calib. Nothing is typed a second time.
  * psi.js (the Psi procedure and its WebAssembly module), index.html and js/ are COPIED from online/grt_calib/ by
    this build (COPIED below); tests/test_grt_nocue_plan.py fails while a copy differs. Edit them in grt_calib/.
  * experiment.js is NOT shared: grt_nocue/experiment.js is this project's own source.
What is this project's own: the texts taken from GRTv3_nocue_EN.py (adapt_text below), the plan's geometry and timing
entries (no cue frame, no options, no box picture), the timeline figure, and the noise samples (the seeds carry the
design's name, so the two projects do not play the same waveforms).

RESP_LIMIT_S is the value of grt_calib (3 s from the onset of the response screen). There the probe has been seen and
heard before the clock starts; here the probe's sound is played INSIDE those 3 s. Whether 3 s is still the right limit
is the researcher's decision (DECISIONS 46, "還沒決定的").
"""
import contextlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import make_grt_calib_stimuli as G  # noqa: E402

DESIGN = "grt_nocue"
VERSION = 1                     # 1: the no-cue procedure, with everything grt_calib has at its version 7 (mouse, full screen, per-trial upload, Prolific)
BUILT = "2026-12-24"            # a fixed date keeps conditions.json reproducible
OUT = os.path.join(HERE, DESIGN)
SOURCE = os.path.join(HERE, "grt_calib")
LAB_SCRIPT = os.path.join(ROOT, "GRTv3_nocue_EN.py")
COPIED = ["psi.js", "index.html", "js/jspsych.js", "js/jspsych.css", "js/plugin-html-keyboard-response.js",
          "js/plugin-audio-keyboard-response.js", "js/plugin-preload.js"]
FB_FRAMED = "The correct corner is framed."
# The completion code of the Prolific study that points at THIS project ("" = none yet). Never invent one (online/PROLIFIC.md).
PROLIFIC_COMPLETION_CODE = ""
# Names make_grt_calib_stimuli.py reads from the lab program that the no-cue program does not have or does not use.
NOT_HERE = ("GAP",)             # the distance between an option's label and its colour: there are no options here
NO_COMPONENT = ("Cue", "BOX", "UL")   # components of GRTv3_ada_EN.py that the no-cue program does not have: the cue frame, the box picture, an option's label


def adapt_text(strings, C):
    """The two instruction pages of GRTv3_nocue_EN.py with the sentences about the session's structure replaced (online
    there is no practice and no main experiment) and the answer limit said. Everything else is the lab's wording."""
    old_w = "This session has two parts: a short calibration, then the main experiment. Please make sure you are wearing the headphones before continuing."
    new_w = ("This session is the calibration of a memory task. It has two parts, colour and then sound, and takes about 30 minutes. "
             "It is for people whose first language is English. "
             "Please use wired headphones (not Bluetooth or other wireless ones, which delay the sound) and sit somewhere quiet. "
             "You answer with a mouse: a laptop trackpad or a touch screen will not do. "
             "Set the volume to a comfortable level during the headphone check that follows, and do not change it afterwards.")
    old_i = ("The session has four parts: colour calibration, sound calibration, a short practice, then the main experiment in four blocks with a rest after each one. "
             "During calibration and practice the correct corner is framed after each answer.")
    new_i = (f"The session has two parts: colour calibration ({C['N_ADAPT_COL']} trials), then sound calibration ({C['N_ADAPT_SND']} trials), with a rest in between. "
             "After each answer the correct corner is framed.")
    old_s = "Answer as accurately as you can - speed is not important."
    new_s = (f"You have {G.RESP_LIMIT_S:g} seconds to answer, counted from the moment the item and the four frames appear; after that the trial is counted as no response. "
             "Answer as accurately as you can within that time.")
    if C["RESPONSE_MODE"] != "mouse":
        raise SystemExit("the online page answers with the mouse; the lab program's RESPONSE_MODE is " + repr(C["RESPONSE_MODE"]))
    said = ("press the left mouse button on it and keep it pressed", "Let the button go there, then click that frame once", "The first six trials are practice")
    for old, s in ((old_w, strings["text"]), (old_i, strings["instruction_normal_text"]), (old_s, strings["instruction_normal_text"]),
                   (C["KEYS_INSTRUCTION"], strings["instruction_normal_text"])) + tuple((t, C["MOUSE_INSTRUCTION"]) for t in said):
        if old not in s:
            raise SystemExit(f"the instruction text of {os.path.basename(LAB_SCRIPT)} has changed; adapt_text() must be looked at again ({old[:50]!r})")
    if C["N_MOUSE_PRACTICE"] != 6:
        raise SystemExit("MOUSE_INSTRUCTION says 'six' practice trials; N_MOUSE_PRACTICE is " + repr(C["N_MOUSE_PRACTICE"]))
    instr = strings["instruction_normal_text"].replace(C["KEYS_INSTRUCTION"], C["MOUSE_INSTRUCTION"])
    return strings["text"].replace(old_w, new_w), instr.replace(old_i, new_i).replace(old_s, new_s)


_plan_static_calib = G.plan_static


def plan_static(ns):
    """grt_calib's plan_static run on GRTv3_nocue_EN.py, then the entries of the cue and of the options taken out and
    this procedure's own put in."""
    p = _plan_static_calib(ns)
    for k in ("cue_frame", "cue_item"):                 # there is no cue: the response screen follows the held circle at once
        p["timing"].pop(k)
    for k in ("gap", "box", "label_height", "cue_frame_line", "keys_image"):     # no options, no box picture, no key picture
        p["geometry"].pop(k)
    p["geometry"]["frame_line"] = component_kwargs(FRAME_COMPONENT)["lineWidth"]   # the four empty frames (px, as PsychoPy's lineWidth)
    sq = component_kwargs("colorUR")["width"]
    if component_kwargs(FRAME_COMPONENT)["width"] != sq:
        raise SystemExit("the empty frames are not the size of the studied squares")
    if p["geometry"]["fb_frame"] != [sq, sq] or p["mouse"]["hit"] != [sq, sq]:
        raise SystemExit("the frames are the size of the studied squares, and a click counts inside the frame: fb_frame and MOUSE_HIT_W / _H "
                         f"of {os.path.basename(LAB_SCRIPT)} should both be {sq} x {sq}")
    p["procedure"] = "no_cue"
    return p


FRAME_COMPONENT = "frameUR"     # one of the four empty frames of GRTv3_nocue_EN.py (frameUR, frameUL, frameBL, frameBR): its line width

_component_kwargs_calib = G.component_kwargs


def component_kwargs(name):
    """As grt_calib's, except that a component this program does not have gives empty values (plan_static takes those entries out)."""
    if name in NO_COMPONENT:
        return dict(lineWidth=None, size=(None, None), height=None)
    return _component_kwargs_calib(name)


def timeline_figure(cond, path):
    """One trial on a time axis, drawn from conditions.json. Figure text in English."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 160, "axes.unicode_minus": False})
    T = cond["timing"]
    t_mask = max(T["start"]) + T["dur"]; t_ready = t_mask + T["mask_dur"]
    hold = 0.5                                                  # drawn, not timed: the response screen waits until the button is held
    t_task = t_ready + hold; rt = T["resp_limit"]
    t_fb = t_task + rt; t_blank = t_fb + T["feedback"]; t_end = t_blank + T["feedback_blank"]
    rows = [("picture", [(0, T["fix_dur"], "+", "#b0b0b0")] + [(s0, T["dur"], f"item {i + 1}", "#8e7cc3") for i, s0 in enumerate(T["start"])]
             + [(t_mask, T["mask_dur"], "mask", "#555555"), (t_ready, hold, "circle", "#dddddd"),
                (t_task, rt, f"probe colour on the centre + four empty frames, up to {rt:g} s", "#f1c232"),
                (t_fb, T["feedback"], "correct corner framed", "#93c47d"), (t_blank, T["feedback_blank"], "", "#b0b0b0")]),
            ("sound", [(s0, 0.609, "[bi] + noise", "#6fa8dc") for s0 in T["start"]] + [(t_mask, T["mask_dur"], "noise", "#555555"), (t_task, 0.609, "probe sound", "#6fa8dc")]),
            ("mouse", [(t_ready, hold, "hold", "#e69138"), (t_task, rt, "drag to a corner, let go, click the frame", "#c27ba0")])]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    for y, (name, bars) in enumerate(rows):
        for x0, w, lab, colr in bars:
            ax.barh(2 - y, w, left=x0, height=0.62, color=colr, edgecolor="white", lw=0.8)
            if lab and w >= 0.45:
                ax.text(x0 + w / 2, 2 - y, lab, ha="center", va="center", fontsize=6.4, color="white" if colr in ("#555555", "#8e7cc3", "#6fa8dc", "#c27ba0") else "black")
    for x0, lab, ha in ((0, "study", "left"), (t_mask, "mask", "right"), (t_ready, "start circle", "left"), (t_task, "response screen: the path is recorded", "left"), (t_fb, "feedback", "left")):
        ax.axvline(x0, color="#999999", lw=0.6, ls=":", ymin=0.02, ymax=0.92)
        ax.text(x0 + (0.04 if ha == "left" else -0.04), 2.52 if lab != "start circle" else 2.78, lab, fontsize=7.8, color="#333333", ha=ha)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["picture", "sound", "mouse"]); ax.set_ylim(-0.5, 3.0); ax.set_xlim(0, t_end + 0.1)
    ax.set_xticks([0, T["fix_dur"]] + [s0 + T["dur"] for s0 in T["start"]] + [t_ready, t_task, t_fb, t_blank, t_end])
    ax.set_xticklabels([f"{v:g}" for v in [0, T["fix_dur"]] + [s0 + T["dur"] for s0 in T["start"]]] + [f"{t_ready:g}", "held", "", "", ""]); ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("seconds from the start of the trial. The response screen comes as soon as the button is held on the circle:\n"
                  f"that wait is the participant's (drawn here as {hold:g} s). Feedback follows the answer click at once.", fontsize=8)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


@contextlib.contextmanager
def configured():
    """make_grt_calib_stimuli with this project's values; the original values are put back on the way out (a test
    session imports both builds into one process)."""
    new = dict(OUT=OUT, STIM=os.path.join(OUT, "stim"), LAB_SCRIPT=LAB_SCRIPT, DESIGN=DESIGN, VERSION=VERSION, BUILT=BUILT,
               IMAGES={}, FB_FRAMED=FB_FRAMED, PROLIFIC_COMPLETION_CODE=PROLIFIC_COMPLETION_CODE,
               CONSTANTS=[c for c in G.CONSTANTS if c not in NOT_HERE],
               adapt_text=adapt_text, plan_static=plan_static, timeline_figure=timeline_figure, component_kwargs=component_kwargs)
    old = {k: getattr(G, k) for k in new}
    for k, v in new.items():
        setattr(G, k, v)
    try:
        yield G
    finally:
        for k, v in old.items():
            setattr(G, k, v)


def copy_page_files():
    for rel in COPIED:
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(SOURCE, rel), dst)


def main():
    if not os.path.exists(os.path.join(OUT, "experiment.js")):
        raise SystemExit("online/grt_nocue/experiment.js is missing: it is this project's own source, not a build product")
    copy_page_files()                                 # psi.js first: the plan records its module's checksum
    with configured():
        G.main()


if __name__ == "__main__":
    if "--timeline" in sys.argv:                      # only redraw timeline.png from the existing plan
        timeline_figure(json.load(open(os.path.join(OUT, "conditions.json"), encoding="utf-8")), os.path.join(OUT, "timeline.png"))
    else:
        main()
