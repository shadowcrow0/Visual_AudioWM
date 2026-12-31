"""Build the ONLINE GRT WITH A RETRO-CUE (online/grt_retrocue/): GRTv3_retrocue_EN.py as a page, every sound pre-mixed.

    python online/make_grt_retrocue_stimuli.py           # writes grt_retrocue/stim/*, conditions.json, timeline.png, and the copied page files
    python online/pack_stimuli.py grt_retrocue           # stim/ -> bundles/
    python online/check_pavlovia_deploy.py --pilot grt_retrocue --write-manifest

What this project is (researcher, 2026-12-31, DECISIONS 55): the third GRT program. A study item is a colour x syllable
pair that also has a SHAPE (square or circle) and a KIND OF NOISE (steady or pulsing; one spectrum, snr_audio.NOISE_KINDS);
the four shape x noise combinations are dealt to the four items anew on every trial. After the mask, once the start
circle is held, a CUE is on the screen centre for CUE_DUR: a grey shape and a noise without speech, which fit exactly
one studied item (valid: the probed item; invalid: another one), or a fixation cross (no cue). Then the response screen
of online/grt_nocue/: the probe on the centre and four empty frames; the answer is the corner where the probed item was
studied. It is a separate program: its own lab script, page (grt_retrocue/experiment.js), Pavlovia project and files.

What this page runs that the two other online GRT pages do not: after the two calibration blocks it goes on with the
lab program's PRACTICE (N_PRACTICE trials with the cue and feedback) and its MAIN blocks (with the cue, no feedback) at
the participant's own levels. Without them there would be no cue anywhere: the lab program gives none during
calibration. How many main blocks the online session has is ONLINE_MAIN_BLOCKS below.

What is shared, and how (as online/make_grt_nocue_stimuli.py):
  * the BUILD is online/make_grt_calib_stimuli.py, run with this project's values (`configured()`): sounds, masks, the
    Psi set-up, the colours and the constants are read out of GRTv3_retrocue_EN.py. Nothing is typed a second time.
  * psi.js, index.html and js/ are COPIED from online/grt_calib/ (COPIED below). Edit them there.
  * experiment.js is this project's own source.
This project's own: the pulsing versions of every level and the cue noises (extra_sounds below, through the hook
EXTRA_SOUNDS of the shared build), the whole colour table (the main blocks need the colour of any arc length, not only
of the calibration grid), the texts, the cue's timing and geometry.

Sounds of the main blocks. The page cannot mix. The participant's two SNR levels are therefore SNAPPED to the nearest
of the 100 signed levels of the calibration grid (0.36 dB apart, so at most 0.18 dB off); the exact estimates are in
final_snr_hi / final_snr_lo and the levels played in snr_hi / snr_lo of every row. Colours are not snapped: the page
looks them up in the lab's table as colour_for does.
"""
import ast
import contextlib
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import make_grt_calib_stimuli as G  # noqa: E402

DESIGN = "grt_retrocue"
VERSION = 1                     # 1: the retro-cue procedure, with everything grt_nocue has at its version 1 (mouse, full screen, per-trial upload, Prolific)
BUILT = "2026-12-31"            # a fixed date keeps conditions.json reproducible
OUT = os.path.join(HERE, DESIGN)
SOURCE = os.path.join(HERE, "grt_calib")
LAB_SCRIPT = os.path.join(ROOT, "GRTv3_retrocue_EN.py")
COPIED = ["psi.js", "index.html", "js/jspsych.js", "js/jspsych.css", "js/plugin-html-keyboard-response.js",
          "js/plugin-audio-keyboard-response.js", "js/plugin-preload.js"]
FB_FRAMED = "The correct corner is framed."
# The completion code of the Prolific study that points at THIS project ("" = none yet). Never invent one (online/PROLIFIC.md).
PROLIFIC_COMPLETION_CODE = ""
# How many of the lab program's main blocks (BLOCK_SIZE trials each) the online session runs. The lab runs all of them
# (N_PER_CELL * 16 / BLOCK_SIZE = 4): that is the value here, which makes the session about two hours long.
# A DEFAULT AWAITING THE RESEARCHER (DECISIONS 55, "還沒決定的"). With fewer blocks the cells are no longer balanced
# over the session: a block holds 9 trials of each item x serial-position cell, but 4 or 5 valid, 2 or 3 invalid and
# 2 or 3 no-cue trials of it.
ONLINE_MAIN_BLOCKS = 4
N_FIXED_PULSING = 15            # pulsing samples of the clear level (the colour block plays two pulsing items a trial; 30 steady ones serve up to three)
N_CUE = 12                      # cue noises (no speech) per kind of noise; one drawn at random per trial with a cue
NOT_HERE = ("GAP",)             # as grt_nocue: there are no options, so no distance between an option's label and its colour
NO_COMPONENT = ("Cue", "BOX", "UL")   # components of GRTv3_ada_EN.py this program does not have
FRAME_COMPONENT = "frameUR"     # one of the four empty frames: its line width
# Constants of GRTv3_retrocue_EN.py that the two other programs do not have
OWN_CONSTANTS = ["CUE_MIX", "CUE_DUR", "CUE_GAP", "SHAPES", "NOISE_KINDS", "PROBE_FORM", "PREMAIN_PROBE_FORM", "N_PER_CELL", "BLOCK_SIZE",
                 "N_PRACTICE", "STUDY_CIRCLE_RADIUS", "PROBE_DIAMOND_SIDE", "CUE_GREY"]
MAIN_NOTE_S = 1.0               # main blocks: how long a reminder about the mouse stays (GRTv3_retrocue_EN.py, `core.wait(1.0)` after the answer)


def seconds_per_trial(C, feedback):
    """A rough length of one trial, for the sentence that tells the participant how long the session is: study list,
    mask, about 0.5 s until the circle is held, the cue, about 2 s for the answer, and the feedback where there is one."""
    return max(C["START"]) + C["DUR"] + C["MASK_DUR"] + 0.5 + C["CUE_DUR"] + C["CUE_GAP"] + 2.0 + ((C["FEEDBACK_SEC"] + 0.3) if feedback else 0.0)


def session_minutes(C):
    pre = C["N_MOUSE_PRACTICE"] + C["N_ADAPT_COL"] + C["N_ADAPT_SND"] + C["N_PRACTICE"]
    s = pre * seconds_per_trial(C, True) + ONLINE_MAIN_BLOCKS * C["BLOCK_SIZE"] * seconds_per_trial(C, False)
    return int(math.ceil((s / 60.0 + 5.0) / 10.0) * 10)          # + 5 min for the pages, the headphone check and the rests; rounded up to 10


NUMBER_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def adapt_text(strings, C):
    """The two instruction pages of GRTv3_retrocue_EN.py with the sentences that are about the lab (length of the
    session, speed) replaced, and the answer limit said. Everything else is the lab's wording."""
    old_w = "This session has two parts: a short calibration, then the main experiment. Please make sure you are wearing the headphones before continuing."
    new_w = (f"This session is a memory task. It has four parts: colour calibration, sound calibration, a short practice, then the main experiment. "
             f"Together they take about {session_minutes(C)} minutes. "
             "It is for people whose first language is English. "
             "Please use wired headphones (not Bluetooth or other wireless ones, which delay the sound) and sit somewhere quiet. "
             "You answer with a mouse: a laptop trackpad or a touch screen will not do. "
             "Set the volume to a comfortable level during the headphone check that follows, and do not change it afterwards.")
    old_i = ("The session has four parts: colour calibration, sound calibration, a short practice, then the main experiment in four blocks with a rest after each one. "
             "During calibration and practice the correct corner is framed after each answer.")
    new_i = (f"The session has four parts: colour calibration ({C['N_ADAPT_COL']} trials), sound calibration ({C['N_ADAPT_SND']} trials), "
             f"a short practice ({C['N_PRACTICE']} trials), then the main experiment in {NUMBER_WORD.get(ONLINE_MAIN_BLOCKS, ONLINE_MAIN_BLOCKS)} "
             f"block{'s' if ONLINE_MAIN_BLOCKS != 1 else ''} of {C['BLOCK_SIZE']} trials with a rest after each one. "
             "During calibration and practice the correct corner is framed after each answer.")
    old_s = "Answer as accurately as you can - speed is not important."
    new_s = (f"You have {G.RESP_LIMIT_S:g} seconds to answer, counted from the moment the item and the four frames appear; after that the trial is counted as no response. "
             "Answer as accurately as you can within that time.")
    if C["RESPONSE_MODE"] != "mouse":
        raise SystemExit("the online page answers with the mouse; the lab program's RESPONSE_MODE is " + repr(C["RESPONSE_MODE"]))
    said = ("press the left mouse button on it and keep it pressed", "Let the button go there, then click that frame once", "The first six trials are practice",
            "a hint may appear in the middle of the screen: a grey shape together with a short noise")
    for old, s in ((old_w, strings["text"]), (old_i, strings["instruction_normal_text"]), (old_s, strings["instruction_normal_text"]),
                   (C["KEYS_INSTRUCTION"], strings["instruction_normal_text"])) + tuple((t, C["MOUSE_INSTRUCTION"]) for t in said):
        if old not in s:
            raise SystemExit(f"the instruction text of {os.path.basename(LAB_SCRIPT)} has changed; adapt_text() must be looked at again ({old[:50]!r})")
    if C["N_MOUSE_PRACTICE"] != 6:
        raise SystemExit("MOUSE_INSTRUCTION says 'six' practice trials; N_MOUSE_PRACTICE is " + repr(C["N_MOUSE_PRACTICE"]))
    instr = strings["instruction_normal_text"].replace(C["KEYS_INSTRUCTION"], C["MOUSE_INSTRUCTION"])
    return strings["text"].replace(old_w, new_w), instr.replace(old_i, new_i).replace(old_s, new_s)


def rest_messages(C):
    """The lab program's messages between the parts of the session, read from its `rest_msg = ...` statements. The
    numbers a message is built with at run time are left as {correct}, {pct} and {done} for the page to fill in.
    What is said to a participant in the lab only ("tell the experimenter now") is taken out."""
    env = {"__builtins__": {}, "N_PRACTICE": C["N_PRACTICE"], "practice_correct": 987654, "pct": 12345.0, "done_blocks": 424242,
           "n_blocks": ONLINE_MAIN_BLOCKS, "_key_lines": "", "MOUSE_PRACTICE_DONE": C["MOUSE_PRACTICE_DONE"]}
    msgs = []
    for node in sorted((n for n in ast.walk(G._lab_tree()) if isinstance(n, ast.Assign) and G._target_names(n) == ["rest_msg"]), key=lambda n: n.lineno):
        msgs.append(eval(compile(ast.Expression(node.value), LAB_SCRIPT, "eval"), env))
    pick = lambda start: next(m for m in msgs if m.startswith(start))                           # noqa: E731
    lab_only = "If that felt like guessing, tell the experimenter now.\n\n"
    done = pick("Practice finished")
    if lab_only not in done:
        raise SystemExit(f"{os.path.basename(LAB_SCRIPT)}: the message after the practice has changed; rest_messages() must be looked at again")
    fill = lambda m: m.replace("987654", "{correct}").replace("12345", "{pct}").replace("424242", "{done}")   # noqa: E731
    return dict(rest_after_sound=pick("Part 2 (sound calibration) finished"), practice_wm_done=fill(done.replace(lab_only, "")), block_done=fill(pick("Block ")))


def component_kwargs(name):
    """Keyword arguments of the PsychoPy component `name = visual.X(...)`. In GRTv3_retrocue_EN.py a study shape's
    name is bound twice (the Rect, then the ShapeSet that holds the Rect and a Circle): the `visual.` call is taken."""
    if name in NO_COMPONENT:
        return dict(lineWidth=None, size=(None, None), height=None)
    for node in sorted((n for n in ast.walk(G._lab_tree()) if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
        v = node.value
        if G._target_names(node) == [name] and isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and getattr(v.func.value, "id", None) == "visual":
            kw = {}
            for k in v.keywords:
                try:
                    kw[k.arg] = eval(compile(ast.Expression(k.value), LAB_SCRIPT, "eval"), {"__builtins__": {}}, {})
                except Exception:
                    pass
            return kw
    raise SystemExit(f"{os.path.basename(LAB_SCRIPT)} no longer has a component called {name}")


def psychopy_rgb_hex(rgb):
    """PsychoPy's rgb (-1 .. 1 per channel) as '#rrggbb'."""
    return "#" + "".join(f"{int(round((v + 1) / 2 * 255)):02x}" for v in rgb)


_plan_static_calib = G.plan_static


def plan_static(ns):
    """grt_calib's plan_static run on GRTv3_retrocue_EN.py; the entries of the cue FRAME and of the options are taken
    out (as for grt_nocue) and this procedure's own are put in."""
    p = _plan_static_calib(ns)
    C = {k: ns[k] for k in G.CONSTANTS}
    for k in ("cue_frame", "cue_item"):                 # GRTv3_ada_EN.py's cue: a frame at a corner, then the probe inside it
        p["timing"].pop(k)
    for k in ("gap", "box", "label_height", "cue_frame_line", "keys_image"):
        p["geometry"].pop(k)
    p["geometry"]["frame_line"] = component_kwargs(FRAME_COMPONENT)["lineWidth"]
    sq = component_kwargs("colorUR")["width"]
    if component_kwargs(FRAME_COMPONENT)["width"] != sq or component_kwargs("cue_square")["width"] != sq:
        raise SystemExit("the empty frames and the cue's square are not the size of the studied squares")
    if p["geometry"]["fb_frame"] != [sq, sq] or p["mouse"]["hit"] != [sq, sq]:
        raise SystemExit("the frames are the size of the studied squares, and a click counts inside the frame: fb_frame and MOUSE_HIT_W / _H "
                         f"of {os.path.basename(LAB_SCRIPT)} should both be {sq} x {sq}")
    p["procedure"] = "retro_cue"
    p["geometry"].update(circle_radius=C["STUDY_CIRCLE_RADIUS"], diamond_side=C["PROBE_DIAMOND_SIDE"], cue_grey=psychopy_rgb_hex(C["CUE_GREY"]))
    p["timing"].update(cue_dur=C["CUE_DUR"], cue_gap=C["CUE_GAP"], main_note=MAIN_NOTE_S)
    if C["SHAPES"] != ["square", "circle"] or C["NOISE_KINDS"] != ["steady", "pulsing"]:
        raise SystemExit("experiment.js draws 'square' and 'circle' and the build mixes 'steady' and 'pulsing'; the lab program now has " + repr((C["SHAPES"], C["NOISE_KINDS"])))
    if C["PROBE_FORM"] not in ("as_studied", "neutral") or C["PREMAIN_PROBE_FORM"] not in ("as_studied", "neutral"):
        raise SystemExit("PROBE_FORM / PREMAIN_PROBE_FORM must be 'as_studied' or 'neutral'")
    # the main blocks, as the lab program builds them
    mix_n = sum(C["CUE_MIX"].values())
    per_cell = {k: C["N_PER_CELL"] * v // mix_n for k, v in C["CUE_MIX"].items()}
    lab_blocks = 16 * C["N_PER_CELL"] // C["BLOCK_SIZE"]
    if sum(per_cell.values()) != C["N_PER_CELL"] or per_cell["invalid"] % 3 or not 1 <= ONLINE_MAIN_BLOCKS <= lab_blocks:
        raise SystemExit(f"per cell {per_cell}, {ONLINE_MAIN_BLOCKS} online blocks of the lab's {lab_blocks}: not a plan experiment.js can build")
    p["main"] = dict(blocks=ONLINE_MAIN_BLOCKS, lab_blocks=lab_blocks, block_size=C["BLOCK_SIZE"], n_per_cell=C["N_PER_CELL"], per_cell=per_cell)
    p["practice_wm"] = dict(n=C["N_PRACTICE"])
    # every colour of the lab's table: colour_for(arc) = the entry nearest to arc (GRTv3_retrocue_EN.py, colour_for)
    p["colour"]["lut_hex"] = list(ns["_LUT_HEX"])
    p["text"].update(rest_messages(C))
    p["text"]["fb_main_void"] = p["text"]["fb_void"]
    return p


def extra_sounds(make, mixer, levels, fixed, ns):
    """The sounds only this project has: a PULSING version of every signed level and of the clear level, and the cue
    noises (noise without speech, one set per kind). Returns (entries of the plan's "sound", bundle groups)."""
    import sft_noise
    C = {k: ns[k] for k in ("ADAPT_FIX_SNR", "CUE_DUR", "NOISE_KINDS")}
    pulsing = []
    for lv in levels:
        e = dict(j=lv["j"], hi=[], lo=[])
        for sign, key in ((+1, "hi"), (-1, "lo")):
            for n in range(1, G.N_PER_LEVEL + 1):
                e[key].append(dict(make(sign * lv["db"], sft_noise.seed_for(DESIGN, "snd", "pulsing", lv["j"], key, n), "p" + G.level_name(lv["j"], sign, n), kind="pulsing"), kind="pulsing"))
        pulsing.append(e)
    fixed_p = [dict(make(C["ADAPT_FIX_SNR"], sft_noise.seed_for(DESIGN, "fix", "pulsing", n), f"pfix_{n:02d}.wav", kind="pulsing"), kind="pulsing") for n in range(1, N_FIXED_PULSING + 1)]
    cue = {}
    for kind in C["NOISE_KINDS"]:
        cue[kind] = []
        for n in range(1, N_CUE + 1):
            seed = sft_noise.seed_for(DESIGN, "cue", kind, n); name = f"cue_{kind}_{n:02d}.wav"
            path = mixer.make_cue(kind, C["CUE_DUR"], tag="x", seed=seed)
            mixer.drain_log()
            shutil.move(path, os.path.join(G.STIM, name))
            cue[kind].append(dict(file=name, kind=kind, seed=str(seed), dur=C["CUE_DUR"]))
    groups = {"pfix": [s["file"] for s in fixed_p], "cue": [s["file"] for k in C["NOISE_KINDS"] for s in cue[k]]}
    for b in range(0, len(pulsing), G.LEVELS_PER_BUNDLE):
        groups[f"p{b // G.LEVELS_PER_BUNDLE}"] = [s["file"] for lv in pulsing[b:b + G.LEVELS_PER_BUNDLE] for key in ("hi", "lo") for s in lv[key]]
    return dict(kinds=list(C["NOISE_KINDS"]), pulsing=dict(levels=pulsing, fixed=fixed_p), cue=dict(dur=C["CUE_DUR"], samples=cue)), groups


def timeline_figure(cond, path):
    """One trial on a time axis, drawn from conditions.json. Figure text in English."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 160, "axes.unicode_minus": False})
    T = cond["timing"]
    t_mask = max(T["start"]) + T["dur"]; t_ready = t_mask + T["mask_dur"]
    hold = 0.5                                                  # drawn, not timed: the cue waits until the button is held
    t_cue = t_ready + hold; t_task = t_cue + T["cue_dur"] + T["cue_gap"]; rt = T["resp_limit"]
    t_fb = t_task + rt; t_blank = t_fb + T["feedback"]; t_end = t_blank + T["feedback_blank"]
    dark = ("#555555", "#8e7cc3", "#6fa8dc", "#c27ba0", "#7f7f7f")
    rows = [("picture", [(0, T["fix_dur"], "+", "#b0b0b0")] + [(s0, T["dur"], f"item {i + 1}", "#8e7cc3") for i, s0 in enumerate(T["start"])]
             + [(t_mask, T["mask_dur"], "mask", "#555555"), (t_ready, hold, "circle", "#dddddd"), (t_cue, T["cue_dur"], "cue: grey shape (or +)", "#7f7f7f"),
                (t_task, rt, f"probe on the centre + four empty frames, up to {rt:g} s", "#f1c232"),
                (t_fb, T["feedback"], "correct corner framed", "#93c47d"), (t_blank, T["feedback_blank"], "", "#b0b0b0")]),
            ("sound", [(s0, 0.609, "[bi] + noise", "#6fa8dc") for s0 in T["start"]] + [(t_mask, T["mask_dur"], "noise", "#555555"), (t_cue, T["cue_dur"], "cue: noise alone", "#7f7f7f"),
                       (t_task, 0.609, "probe sound", "#6fa8dc")]),
            ("mouse", [(t_ready, hold + T["cue_dur"] + T["cue_gap"], "hold", "#e69138"), (t_task, rt, "drag to a corner, let go, click the frame", "#c27ba0")])]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    for y, (name, bars) in enumerate(rows):
        for x0, w, lab, colr in bars:
            ax.barh(2 - y, w, left=x0, height=0.62, color=colr, edgecolor="white", lw=0.8)
            if lab and w >= 0.45:
                ax.text(x0 + w / 2, 2 - y, lab, ha="center", va="center", fontsize=6.2, color="white" if colr in dark else "black")
    for x0, lab, ha, up in ((0, "study", "left", 0), (t_mask, "mask", "right", 0), (t_ready, "start circle", "left", 1), (t_cue, "cue", "left", 0),
                            (t_task, "response screen: the path is recorded", "left", 0), (t_fb, "feedback (calibration, practice)", "left", 0)):
        ax.axvline(x0, color="#999999", lw=0.6, ls=":", ymin=0.02, ymax=0.92)
        ax.text(x0 + (0.04 if ha == "left" else -0.04), 2.78 if up else 2.52, lab, fontsize=7.6, color="#333333", ha=ha)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["picture", "sound", "mouse"]); ax.set_ylim(-0.5, 3.0); ax.set_xlim(0, t_end + 0.1)
    ticks = [0, T["fix_dur"]] + [s0 + T["dur"] for s0 in T["start"]]
    ax.set_xticks(ticks + [t_ready, t_cue, t_task, t_fb, t_blank, t_end])
    ax.set_xticklabels([f"{v:g}" for v in ticks] + [f"{t_ready:g}", "held", f"+{T['cue_dur'] + T['cue_gap']:g} s", "", "", ""]); ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("seconds from the start of the trial. The cue starts when the button is held on the circle: that wait is the participant's "
                  f"(drawn here as {hold:g} s).\nThe four items differ in shape (square / circle) and in the kind of noise (steady / pulsing); "
                  "calibration trials have no cue (+ for the same time).", fontsize=8)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


@contextlib.contextmanager
def configured():
    """make_grt_calib_stimuli with this project's values; the original values are put back on the way out."""
    new = dict(OUT=OUT, STIM=os.path.join(OUT, "stim"), LAB_SCRIPT=LAB_SCRIPT, DESIGN=DESIGN, VERSION=VERSION, BUILT=BUILT,
               IMAGES={}, FB_FRAMED=FB_FRAMED, PROLIFIC_COMPLETION_CODE=PROLIFIC_COMPLETION_CODE,
               CONSTANTS=[c for c in G.CONSTANTS if c not in NOT_HERE and c not in OWN_CONSTANTS] + OWN_CONSTANTS,
               adapt_text=adapt_text, plan_static=plan_static, timeline_figure=timeline_figure, component_kwargs=component_kwargs,
               EXTRA_SOUNDS=extra_sounds)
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
        raise SystemExit("online/grt_retrocue/experiment.js is missing: it is this project's own source, not a build product")
    copy_page_files()                                 # psi.js first: the plan records its module's checksum
    with configured():
        G.main()


if __name__ == "__main__":
    if "--timeline" in sys.argv:                      # only redraw timeline.png from the existing plan
        timeline_figure(json.load(open(os.path.join(OUT, "conditions.json"), encoding="utf-8")), os.path.join(OUT, "timeline.png"))
    else:
        main()
