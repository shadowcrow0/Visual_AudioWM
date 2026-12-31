"""Build the ONLINE GRT calibration (online/grt_calib/): the two adaptive calibration blocks of GRTv3_ada_EN.py
(72 colour + 72 sound trials, each a full working-memory trial), with every sound pre-mixed by the lab's own mixer.

    python online/make_grt_calib_stimuli.py              # writes grt_calib/stim/*, conditions.json, timeline.png
    python online/pack_stimuli.py grt_calib              # stim/ -> bundles/
    python online/check_pavlovia_deploy.py --pilot grt_calib --write-manifest

Nothing here is a second definition of the experiment. GRTv3_ada_EN.py cannot be imported without PsychoPy, so the
values and the small functions the port needs are taken OUT OF ITS SOURCE with `ast` and executed as they stand
(lab_namespace): the constants, `colour_for`, `_mask_ref_rms`, `make_mask_noise`, and the `AGRTHandler(...)` call.
If the lab program changes, re-running this file changes the online plan with it, and tests/test_grt_calib_plan.py
fails until that is done.

What is pre-mixed, and why these numbers
----------------------------------------
Psi proposes a signed value x from a 100-point grid (AGRT.py:86, dim2steps=100 at GRTv3_ada_EN.py:997); the two sound
levels of the trial are +|x| and -|x| dB (GRTv3_ada_EN.py:1213). The grid is symmetric, so there are 50 magnitudes
and 100 signed levels (-18 ... +18 dB in steps of 0.364 dB). All of them are generated; the grid is NOT coarsened.

N_PER_LEVEL = 3 noise samples per signed level (researcher, 2026-12-07; version 1 had 6, taken in rotation). A trial
plays, at one signed level, at most three sounds: the two studied items that carry that level and, if the target is
one of them, the cue item (GRTv3_ada_EN.py:1221, :1850). The lab mixes a fresh noise sample for every one of them, so
that no two presentations share a waveform (snr_runtime.py:19-21: a shared sample would be a cue one can match by
ear). Three is the smallest number that keeps "never twice within a trial": the page draws the samples of a level at
random, without replacement within a trial. What three does not give: Psi keeps returning to a few levels (in
simulation 10-25 distinct magnitudes per block; the most visited signed level is presented 23-66 times), so each of
its three waveforms is heard about 8-22 times in a block, and a frozen noise sample that is heard again and again
can be learned (snr_audio.py:14). This is not the lab's running noise, and README.md lists it as a deviation.

N_FIXED = 30 samples of the clear level (ADAPT_FIX_SNR, +12 dB) for the colour block, where all five sounds of a
trial are that level: five of the 30 are drawn at random per trial.
N_MASK = 48 audio masks (0.3 s of speech-shaped noise, the lab makes a new one per trial): one drawn at random per trial.

RESP_LIMIT_S: the four options accept an answer for this long from the moment they appear (researcher, 2026-12-07:
2 s for the key answer; 2.5 s since the answer is given with the mouse, see below). Online only: the lab program
waits without a limit. It bounds a trial and so the two blocks.

Seeds are deterministic (sft_noise.seed_for, 63 bits) and are written as STRINGS: a browser stores large integers as
doubles and rounds them. Every file can be rebuilt bit for bit from the token, its dB and its seed:
    snr_runtime.SNRStimulus.rebuild(seed, db)       (sounds)        make_mask_noise in the lab program (masks)
"""
import ast
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import mouse_measures  # noqa: E402   (the distance that counts as "started moving": the page uses the same one for its reminder)
OUT = os.path.join(HERE, "grt_calib")
STIM = os.path.join(OUT, "stim")
LAB_SCRIPT = os.path.join(ROOT, "GRTv3_ada_EN.py")
LUT_JSON = os.path.join(ROOT, "agrt_colour_lut.json")

DESIGN = "grt_calib"
VERSION = 7                     # 1: 6 samples per level in rotation, no answer limit, no questions. 2: 3 at random, 2 s limit, two yes/no questions.
                                # 3: the answer is given with the mouse (start circle, trajectory recorded, 2.5 s limit), mouse required
                                # 4: mouse practice trials first, full screen and 100 % zoom required, every trial sent to Pavlovia at once
                                # 5: the Psi arithmetic of psi.js runs in WebAssembly (same procedure, same numbers to 1e-13; the same bits in every browser)
                                # 6: one more yes/no question before the session: night-light / blue-light filters switched off
                                # 7: Prolific: the link's PROLIFIC_PID / STUDY_ID / SESSION_ID are recorded, and a finished session goes back with the completion code
BUILT = "2026-12-17"            # a fixed date keeps conditions.json reproducible
PLAN_SEED = 20261206            # headphone-check order only; the trial order is drawn in the browser and logged
N_PER_LEVEL = 3
N_FIXED = 30
N_MASK = 48
RESP_LIMIT_S = 3.0              # online only; see the docstring. 2.0 with the key answer (versions 1-2). With the mouse (version 3) the
                                # answer is a drag to a corner, a release and a confirming click, which takes longer than a key
                                # press: 3.0 s. (Kieslich et al. 2020, Exp. 3 "rtmax", used 2.5 s for a move and one click.)
                                # The clock starts when the options appear.
# The mouse answer (version 3, 2026-12-17, DECISIONS 39). A browser cannot move the pointer, so every trial the participant
# presses the left button on a start circle on the screen centre, when the empty frame appears, and keeps it pressed while
# the cue item is shown (researcher, 2026-12-17: a click AFTER the cue item would let them decide first and click then).
# The options follow the cue item at the lab's interval and the trajectory is recorded from their onset.
# Since 2026-12-17 (DECISIONS 40) the lab program answers the same way, and the circle's size, the hint's delay, the
# reminders and the number of practice trials are ITS constants (MOUSE_START_RADIUS, MOUSE_HOLD_HINT_SEC, MOUSE_HOLD_HINT,
# MOUSE_HOLD_TEXT, MOUSE_DRAG_TEXT, N_MOUSE_PRACTICE, MOUSE_PRACTICE_DONE), read from it below.
MOUSE_MIN_INTERVAL_MS = 4       # samples closer in time than this are dropped (at most 250 per second are kept)
# Version 4 (researcher, 2026-12-17), online only:
REQUIRE_FULLSCREEN = True       # the session does not go on outside full screen: a cover with a button comes up until it is back
ZOOM_TOLERANCE = 0.02           # the page counts as zoomed when its size differs from 100 % by more than this (where the browser lets the page see it)
GUARD_POLL_MS = 400             # how often full screen and zoom are looked at, besides the browser's own events
# Prolific: the completion code of the Prolific study that points at this project ("" = none yet; letters and digits). Every
# Prolific study has its own. With no code the last page only says that the ID was recorded. After changing it: rebuild, manifest, push.
PROLIFIC_COMPLETION_CODE = ""
SAVE_EVERY_TRIAL = True         # after every working-memory trial the data so far are sent to Pavlovia (one file per session, replaced each time)
# Pixels per degree in the lab window. The program uses units='deg' with monitor 'testMonitor' (GRTv3_ada_EN.py:220-223).
# PsychoPy converts with the monitor's stored width, distance and pixel count; for an untouched testMonitor those are
# 30 cm, 57 cm and 1024 px, and 1 deg = distance * 0.017455 cm (PsychoPy's flat-screen constant). ASSUMED: the lab
# machine's testMonitor may have been edited (the program prints its values at start, :398-401); see README.
PX_PER_DEG_LAB = 1024 / 30.0 * 57.0 * 0.017455
LEVELS_PER_BUNDLE = 5           # 5 magnitudes x 2 signs x 6 samples = 60 files, about 4.3 MB of base64 per bundle
# The three names below exist so that online/make_grt_nocue_stimuli.py (the no-cue page, its own lab program) can run this
# build with other values; for grt_calib they are what the code had written out.
IMAGES = {"box": "box.png"}     # pictures the page shows: the box on the response screen (the picture of the four keys is not shown online since version 3)
FB_FRAMED = "The correct option is framed."      # the feedback line, checked to be in the lab source
# A hook for online/make_grt_retrocue_stimuli.py (the retro-cue page mixes two kinds of noise and plays a noise without
# speech as the cue): f(make, mixer, levels, fixed, ns) -> (entries added to the plan's "sound", bundle groups added).
# None for grt_calib and grt_nocue: their plans and files come out as before.
EXTRA_SOUNDS = None

# Names taken from the lab program, in the order they are defined there.
CONSTANTS = ["REL_NAME", "N_ADAPT_COL", "N_ADAPT_SND", "N_ADAPT", "FEEDBACK_PRE_MAIN", "FEEDBACK_SEC",
             "OVERALL_ACC", "LAPSE", "SND_TOKEN", "SNR_LIM", "SNR_NAMES", "SND_LABELS", "ITEM_SNR",
             "ADAPT_FIX_ARC", "ADAPT_FIX_SNR", "SND_FEEDBACK",
             "MASK_DUR", "MASK_VISUAL", "MASK_AUDIO", "MASK_NOISE_DB", "MASK_TEX_N", "MASK_SIZE",
             "Fix_Dur", "d", "POS", "NAMES", "START", "DUR", "GAP", "KEY_TO_SLOT",
             "RESPONSE_MODE", "MOUSE_INIT_LIMIT", "MOUSE_LATE_TEXT", "MOUSE_HIT_W", "MOUSE_HIT_H",
             "MOUSE_START_RADIUS", "MOUSE_HOLD_HINT_SEC", "MOUSE_HOLD_HINT", "MOUSE_HOLD_TEXT", "MOUSE_DRAG_TEXT", "N_MOUSE_PRACTICE", "MOUSE_PRACTICE_DONE",
             "KEYS_INSTRUCTION", "MOUSE_INSTRUCTION"]
COLOUR = ["_LUT_HEX", "_LUT_ARC", "colour_for", "_ARC_LIM"]
MASK = ["_mask_ref_rms", "MASK_SR", "MASK_REF_RMS", "MASK_N_SAMP", "make_mask_noise"]
PSI = ["agrt"]


# ---------------------------------------------------------------------------------------------------------------
# Reading the lab program without running it
# ---------------------------------------------------------------------------------------------------------------

def _lab_tree():
    with open(LAB_SCRIPT, encoding="utf-8") as f:
        return ast.parse(f.read())


def _target_names(node):
    """The plain names an assignment binds, or None if it binds anything else (attributes, subscripts)."""
    if isinstance(node, ast.FunctionDef):
        return [node.name]
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return None
    t = node.targets[0]
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
        return [e.id for e in t.elts]
    return None


def lab_exec(names, ns):
    """Execute, in source order, every statement of GRTv3_ada_EN.py that defines one of `names` (and nothing else of
    the program), in the namespace `ns`. A name defined more than once must come out the same every time: the port
    relies on one value, so a second, different definition is an error to look at, not something to pick from."""
    names = set(names); seen = {}
    nodes = [n for n in ast.walk(_lab_tree()) if (_target_names(n) and set(_target_names(n)) <= names)]
    for node in sorted(nodes, key=lambda n: n.lineno):
        exec(compile(ast.Module(body=[node], type_ignores=[]), LAB_SCRIPT, "exec"), ns)
        for nm in _target_names(node):
            if isinstance(node, ast.FunctionDef):
                continue
            val = repr(ns[nm]) if not hasattr(ns[nm], "_psi1") else "handler"
            if nm in seen and seen[nm][0] != val:
                raise SystemExit(f"{os.path.basename(LAB_SCRIPT)}: {nm} is defined at line {seen[nm][1]} and again, differently, at line {node.lineno}")
            seen[nm] = (val, node.lineno)
    missing = names - set(ns)
    if missing:
        raise SystemExit(f"{os.path.basename(LAB_SCRIPT)} no longer defines {sorted(missing)}")
    return ns


def lab_strings():
    """Participant text taken from the lab program: the two instruction pages (component `text=`), the message after
    the colour block (the first literal `rest_msg`), and the feedback wording (checked to be in the source)."""
    tree = _lab_tree(); out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call):
            if node.targets[0].id in ("text", "instruction_normal_text"):
                out[node.targets[0].id] = next(ast.literal_eval(k.value) for k in node.value.keywords if k.arg == "text")
    rest = []
    for node in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Assign) and _target_names(n) == ["rest_msg"]), key=lambda n: n.lineno):
        try:
            rest.append(ast.literal_eval(node.value))
        except ValueError:                         # the later messages are f-strings about practice and the main blocks
            pass
    out["rest_after_colour"] = next(s for s in rest if s.startswith("Part 1"))
    src = open(LAB_SCRIPT, encoding="utf-8").read()
    for s in ("'Correct'", "'No response'", "'Wrong'", repr("\n" + FB_FRAMED)):
        if s not in src:
            raise SystemExit(f"{os.path.basename(LAB_SCRIPT)} no longer contains the feedback text {s}")
    out.update(fb_correct="Correct", fb_noresp="No response", fb_wrong="Wrong", fb_framed=FB_FRAMED)
    return out


def component_kwargs(name):
    """Keyword arguments of the PsychoPy component `name = visual.X(...)`, as far as they are plain values."""
    for node in ast.walk(_lab_tree()):
        if isinstance(node, ast.Assign) and _target_names(node) == [name] and isinstance(node.value, ast.Call):
            kw = {}
            for k in node.value.keywords:
                try:
                    kw[k.arg] = eval(compile(ast.Expression(k.value), LAB_SCRIPT, "eval"), {"__builtins__": {}}, {})
                except Exception:
                    pass
            return kw
    raise SystemExit(f"{os.path.basename(LAB_SCRIPT)} no longer has a component called {name}")


def load_agrt():
    """AGRT.py as a module. It imports PsychoPy at the top for the handler's base class and for logging; the Psi
    arithmetic needs numpy and scipy only. Where PsychoPy is missing, stand-ins for exactly those imports are put in
    sys.modules first (AGRT.py itself is not touched)."""
    if "AGRT" in sys.modules:
        return sys.modules["AGRT"]
    try:
        import psychopy  # noqa: F401
    except ImportError:
        def mod(name, **attrs):
            m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

        class StairHandler:                       # what AGRTHandler uses of it: __init__ and the two lists
            def __init__(self, *a, **k):
                self.data, self.intensities, self.nTrials, self.thisTrialN, self.name = [], [], k.get("nTrials"), -1, k.get("name", "")

            def getExp(self):
                return None

        class TrialHandler:
            def __init__(self, *a, **k):
                pass

        p = mod("psychopy"); p.__path__ = []
        p.logging = mod("psychopy.logging", warning=lambda *a, **k: None)
        mod("psychopy.tools").__path__ = []
        mod("psychopy.tools.fileerrortools", handleFileCollision=lambda f, **k: f)
        mod("psychopy.data", TrialHandler=TrialHandler).__path__ = []
        mod("psychopy.data.staircase", StairHandler=StairHandler)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import AGRT
    return AGRT


def lab_namespace(colour=True, mask=False, psi=False):
    """The lab program's own values and functions. colour: the LUT lookup; mask: the mask level and generator (mixes
    16 noise samples, a second); psi: the AGRTHandler exactly as the program builds it (two tables, a few seconds)."""
    ns = {"np": np, "os": os}
    lab_exec(CONSTANTS, ns)
    if colour or psi:
        with open(LUT_JSON, encoding="utf-8") as f:
            ns["_LUT"] = json.load(f)
        lab_exec(COLOUR, ns)
    if mask:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        import snr_audio
        ns["snr_audio"] = snr_audio
        lab_exec(MASK, ns)
    if psi:
        ns["AGRTHandler"] = load_agrt().AGRTHandler
        lab_exec(PSI, ns)
    return ns


class _FixedSeed:
    """snr_audio with new_seed() answering one given seed, so that the lab's make_mask_noise (which draws its seed
    itself) can be run for a seed that is on record."""
    def __init__(self, module, seed):
        self._m, self._seed = module, int(seed)

    def new_seed(self):
        return self._seed

    def __getattr__(self, name):
        return getattr(self._m, name)


def mask_file(ns, seed, path):
    """One audio mask written by the lab program's make_mask_noise, to `path`. Returns (db, rms, peak scale)."""
    import snr_audio
    tmp = tempfile.mkdtemp(prefix="grt_mask_")
    try:
        run_ns = dict(ns, snr_audio=_FixedSeed(snr_audio, seed), snd=types.SimpleNamespace(outdir=tmp))
        fn = types.FunctionType(ns["make_mask_noise"].__code__, run_ns)
        got_seed, db, rms, made, summary = fn(0)
        assert got_seed == int(seed)
        shutil.move(made, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return float(db), float(rms), float(summary.rsplit("scale=", 1)[1])      # the lab logs the scale only inside its summary string


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def level_name(j, sign, n):
    return f"s{j:02d}{'p' if sign > 0 else 'm'}_{n}.wav"


def psi_wasm_sha256():
    """The checksum of the WebAssembly module that online/grt_calib/psi.js carries (written there by online/build_wasm.py),
    checked against the bytes themselves. The page refuses to run when its psi.js is not this one."""
    import base64
    import hashlib
    import re
    src = open(os.path.join(OUT, "psi.js"), encoding="utf-8").read()
    sha, b64 = re.search(r'const WASM_SHA256 = "([0-9a-f]{64})";', src), re.search(r'const WASM_B64 = "([A-Za-z0-9+/=]+)";', src)
    if not sha or not b64 or hashlib.sha256(base64.b64decode(b64.group(1))).hexdigest() != sha.group(1):
        raise SystemExit("online/grt_calib/psi.js does not carry a WebAssembly module with a matching checksum: run python online/build_wasm.py")
    return sha.group(1)


def adapt_text(strings, C):
    """The lab's two instruction pages with the sentences about the session's structure replaced: online there is no
    practice and no main experiment. Everything else is the lab's wording, character for character."""
    old_w = "This session has two parts: a short calibration, then the main experiment. Please make sure you are wearing the headphones before continuing."
    new_w = ("This session is the calibration of a memory task. It has two parts, colour and then sound, and takes about 30 minutes. "
             "It is for people whose first language is English. "
             "Please use wired headphones (not Bluetooth or other wireless ones, which delay the sound) and sit somewhere quiet. "
             "You answer with a mouse: a laptop trackpad or a touch screen will not do. "
             "Set the volume to a comfortable level during the headphone check that follows, and do not change it afterwards.")
    old_i = ("The session has four parts: colour calibration, sound calibration, a short practice, then the main experiment in four blocks with a rest after each one. "
             "During calibration and practice the correct option is framed after each answer.")
    new_i = (f"The session has two parts: colour calibration ({C['N_ADAPT_COL']} trials), then sound calibration ({C['N_ADAPT_SND']} trials), with a rest in between. "
             "After each answer the correct option is framed.")
    # the lab has no answer limit and says so; online the options take a key for RESP_LIMIT_S seconds
    old_s = "Answer as accurately as you can - speed is not important."
    new_s = (f"You have {RESP_LIMIT_S:g} seconds to answer, counted from the moment the four options appear; after that the trial is counted as no response. "
             "Answer as accurately as you can within that time.")
    # the answer: the lab's own mouse wording (it replaces its key wording with it when RESPONSE_MODE is 'mouse'). Since
    # 2026-12-17 the lab holds a start circle and drags to the option too, so its text is used as it stands.
    if C["RESPONSE_MODE"] != "mouse":
        raise SystemExit("the online page answers with the mouse; the lab program's RESPONSE_MODE is " + repr(C["RESPONSE_MODE"]))
    said = ("press the left mouse button on it and keep it pressed", "Let the button go there, then click that option once", "The first six trials are practice")
    for old, s in ((old_w, strings["text"]), (old_i, strings["instruction_normal_text"]), (old_s, strings["instruction_normal_text"]),
                   (C["KEYS_INSTRUCTION"], strings["instruction_normal_text"])) + tuple((t, C["MOUSE_INSTRUCTION"]) for t in said):
        if old not in s:
            raise SystemExit("the lab program's instruction text has changed; adapt_text() must be looked at again")
    if C["N_MOUSE_PRACTICE"] != 6:
        raise SystemExit("MOUSE_INSTRUCTION says 'six' practice trials; N_MOUSE_PRACTICE is " + repr(C["N_MOUSE_PRACTICE"]))
    instr = strings["instruction_normal_text"].replace(C["KEYS_INSTRUCTION"], C["MOUSE_INSTRUCTION"])
    return strings["text"].replace(old_w, new_w), instr.replace(old_i, new_i).replace(old_s, new_s)


def plan_static(ns):
    """Everything in conditions.json that is read from the lab program and needs no audio: constants, timing, geometry,
    the Psi set-up, the colour of every grid point, the texts. tests/test_grt_calib_plan.py recomputes this and compares."""
    C = {k: ns[k] for k in CONSTANTS}
    col, snd = ns["agrt"]._psi1, ns["agrt"]._psi2
    # colours: what colour_for gives for every grid point, and for the fixed colour of the sound block
    cf = ns["colour_for"]
    colour = dict(lut=dict((k, ns["_LUT"][k]) for k in ("anchor_h", "lstar", "cstar", "arc_min", "arc_max", "step")),
                  arc_range=[float(ns["_LUT_ARC"][0]), float(ns["_LUT_ARC"][-1])],      # what the final levels are clipped to (GRTv3_ada_EN.py:2552)
                  fixed_arc=C["ADAPT_FIX_ARC"], fixed_hex=cf(C["ADAPT_FIX_ARC"]),
                  lo_hex=[cf(-abs(float(x))) for x in col.x], hi_hex=[cf(abs(float(x))) for x in col.x])

    def dim(psi, rng_):
        return dict(range=[float(rng_[0]), float(rng_[1])], steps=len(psi.x), beta_range=[float(psi.beta[0]), float(psi.beta[-1])],
                    x=[float(v) for v in psi.x], first_index=int(psi.nextIntensityIndex))

    geometry = dict(  # degrees of visual angle, as the lab program has them (units='deg', monitor 'testMonitor')
        ecc=float(C["d"]), pos=[[float(a), float(b)] for a, b in C["POS"]], names=C["NAMES"], gap=C.get("GAP"),   # .get: the no-cue program has no options and so no GAP (its build drops the entry)
       
        square=component_kwargs("colorUR")["width"], cue_frame_line=component_kwargs("Cue")["lineWidth"],
        fixation=component_kwargs("Fixation")["size"][0], mask_size=C["MASK_SIZE"], mask_tex_n=C["MASK_TEX_N"],
        box=list(component_kwargs("BOX")["size"]), label_height=component_kwargs("UL")["height"],
        fb_frame=[component_kwargs("fb_frame")["width"], component_kwargs("fb_frame")["height"]], fb_frame_line=component_kwargs("fb_frame")["lineWidth"],
        fb_text_height=component_kwargs("adapt_text")["height"], text_height=component_kwargs("instruction_normal_text")["height"],
        text_wrap=component_kwargs("instruction_normal_text")["wrapWidth"], keys_image=list(component_kwargs("instruction_key_img")["size"]),
        background="#808080",   # Window color=[0,0,0] in PsychoPy's rgb space (-1..1) is mid grey (GRTv3_ada_EN.py:220)
        px_per_deg_lab=PX_PER_DEG_LAB)
    strings = lab_strings()
    welcome, instructions = adapt_text(strings, C)
    timing = dict(fix_dur=C["Fix_Dur"], start=C["START"], dur=C["DUR"], mask_dur=C["MASK_DUR"],
                  cue_frame=1.0, cue_item=1.0,      # GRTv3_ada_EN.py:1948, :1962/:1982, :1996 (Builder-generated comparisons, checked by the plan test)
                  resp_limit=RESP_LIMIT_S,          # online only (the lab has none)
                  feedback=C["FEEDBACK_SEC"], feedback_blank=0.3)   # :2604, :2613
    return dict(
        constants={k: C[k] for k in CONSTANTS if k not in ("d", "POS", "NAMES", "REL_NAME", "KEYS_INSTRUCTION", "MOUSE_INSTRUCTION", "MOUSE_HOLD_HINT",
                                                           "MOUSE_HOLD_TEXT", "MOUSE_DRAG_TEXT", "MOUSE_PRACTICE_DONE")}
        | {"REL_NAME": {str(k): v for k, v in C["REL_NAME"].items()}},
        mouse=dict(start_radius=C["MOUSE_START_RADIUS"], hit=[C["MOUSE_HIT_W"], C["MOUSE_HIT_H"]], init_dist=mouse_measures.INIT_DIST,
                   init_limit=C["MOUSE_INIT_LIMIT"], min_interval_ms=MOUSE_MIN_INTERVAL_MS, hold_hint_after_ms=int(round(1000 * C["MOUSE_HOLD_HINT_SEC"]))),
        # practice for handling the mouse (the lab's N_MOUSE_PRACTICE): colour-block trials at the two ends of the colour grid
        practice=dict(n=C["N_MOUSE_PRACTICE"], k_lo=0, k_hi=len(col.x) - 1),
        display=dict(require_fullscreen=REQUIRE_FULLSCREEN, zoom_tolerance=ZOOM_TOLERANCE, poll_ms=GUARD_POLL_MS),
        save=dict(every_trial=SAVE_EVERY_TRIAL),
        prolific=dict(completion_code=PROLIFIC_COMPLETION_CODE),
        timing=timing, geometry=geometry,
        psi=dict(lapse=C["LAPSE"], delta=float(col.delta), overall_acc=C["OVERALL_ACC"], wasm_sha256=psi_wasm_sha256(),
                 colour=dim(col, [-ns["_ARC_LIM"], ns["_ARC_LIM"]]), sound=dim(snd, [-C["SNR_LIM"], C["SNR_LIM"]])),
        colour=colour,
        text=dict(welcome=welcome, instructions=instructions, rest_after_colour=strings["rest_after_colour"],
                  fb_correct=strings["fb_correct"], fb_noresp=strings["fb_noresp"], fb_wrong=strings["fb_wrong"], fb_framed=strings["fb_framed"],
                  # the two requirements, asked before anything else (online only)
                  ask_native="Is English your first language?",
                  sorry_native="This study is only for people whose first language is English, so the session ends here.",
                  ask_mouse="Are you using a mouse (not a laptop trackpad, not a touch screen)?",
                  sorry_mouse="This study needs a mouse. Please come back to this page when you have one connected.",
                  mouse_check="Mouse check. Move the mouse until the pointer is on the circle, then click the circle with the left mouse button.",
                  mouse_check_bad="That click did not come from a mouse (the browser reports: {type}). This study can only be done with a mouse.",
                  no_pointer="This device does not report a mouse (no pointer that can hover). This study can only be done on a computer with a mouse.",
                  fb_init_late=C["MOUSE_LATE_TEXT"],
                  fb_hold=C["MOUSE_HOLD_TEXT"], fb_drag=C["MOUSE_DRAG_TEXT"], hold_hint=C["MOUSE_HOLD_HINT"],
                  practice_done=C["MOUSE_PRACTICE_DONE"],
                  # full screen and zoom (online only, version 4)
                  fs_gate=("This task runs in full screen, with the browser's zoom at 100 %.\n\n"
                           "1. Press Ctrl and 0 together (on a Mac: Command and 0). That sets the zoom to 100 %.\n"
                           "2. Click the button below to switch to full screen.\n\n"
                           "Please stay in full screen until the task says it is finished: do not press Esc, do not zoom, and do not switch to another window."),
                  fs_button="Go to full screen",
                  fs_lost="The task is no longer in full screen.\n\nClick the button to go back to full screen. The task continues from there.",
                  zoom_lost=("The page is zoomed.\n\nPress Ctrl and 0 together (on a Mac: Command and 0) to set the zoom back to 100 %. "
                             "The task continues as soon as the zoom is back."),
                  fs_unsupported="This browser cannot show a page in full screen, which this task needs. Please use a current version of Chrome, Edge or Firefox on a computer.",
                  fb_void="This trial was interrupted (full screen or zoom) and does not count.",
                  saving="Saving the data. Please do not close this window.",
                  ask_wired="Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?",
                  sorry_wired="This study needs wired headphones. Please come back to this page when you have a pair.",
                  # night-light filters (researcher 2026-12-17, DECISIONS 42): no page can see them, so the participant is asked
                  ask_night="Colours matter in this study. Please switch OFF any night-light or blue-light filter now, and leave it off until the end (Windows: Night light; Mac: Night Shift and True Tone; also apps such as f.lux). Is every such filter switched off?",
                  sorry_night="This study needs the screen's normal colours. Please switch the filter off and open this page again."))


def main():
    os.chdir(ROOT)
    sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
    import sft_noise                                  # only for seed_for (the repository's seed rule); it mixes nothing here
    from snr_runtime import SNRStimulus
    import make_snr_pilot_stimuli as snr_pilot        # headphone-check tones: the generator the other online studies use

    for stale in (STIM, os.path.join(OUT, "bundles")):   # a smaller N_PER_LEVEL must not leave old files behind: every bundles/stim_*.json counts as an upload file
        if os.path.isdir(stale):
            shutil.rmtree(stale)
    os.makedirs(STIM)
    ns = lab_namespace(colour=True, mask=True, psi=True)
    C = {k: ns[k] for k in CONSTANTS}
    agrt = ns["agrt"]
    col, snd = agrt._psi1, agrt._psi2
    steps = len(snd.x)
    if steps % 2 or not np.all(snd.x[steps // 2:] > 0) or not np.all(snd.x[:steps // 2] < 0):
        raise SystemExit("the sound grid is not an even number of points around 0: the level table below assumes it is")
    half = steps // 2

    # ---- sounds: every signed level of the grid, N_PER_LEVEL noise samples each ----
    tmp = tempfile.mkdtemp(prefix="grt_calib_snd_")
    mixer = SNRStimulus(outdir=tmp, token=C["SND_TOKEN"])

    def make(db, seed, name, kind="steady"):
        path = mixer.make(db, tag="x", seed=seed, kind=kind)
        row = mixer.drain_log()[0]
        shutil.move(path, os.path.join(STIM, name))
        return dict(file=name, db=float(db), seed=str(seed), realised_db=round(row["realised_db"], 9), peak_scale=round(row["peak_scale"], 6))

    levels = []
    for j in range(half):
        m = float(snd.x[half + j])                    # the magnitude as the positive half of the grid has it
        mirror = float(abs(snd.x[half - 1 - j]))      # |x| of the mirrored point: equal up to the last bit or two
        lv = dict(j=j, db=m, db_mirror=mirror, hi=[], lo=[])
        for sign, key in ((+1, "hi"), (-1, "lo")):
            for n in range(1, N_PER_LEVEL + 1):
                lv[key].append(make(sign * m, sft_noise.seed_for(DESIGN, "snd", j, key, n), level_name(j, sign, n)))
        levels.append(lv)
    fixed = [make(C["ADAPT_FIX_SNR"], sft_noise.seed_for(DESIGN, "fix", n), f"fix_{n:02d}.wav") for n in range(1, N_FIXED + 1)]
    extra_sound, extra_groups = EXTRA_SOUNDS(make, mixer, levels, fixed, ns) if EXTRA_SOUNDS else ({}, {})
    shutil.rmtree(tmp, ignore_errors=True)

    # ---- audio masks, by the lab's own make_mask_noise ----
    masks = []
    for n in range(1, N_MASK + 1):
        seed = sft_noise.seed_for(DESIGN, "mask", n); name = f"mask_{n:02d}.wav"
        db, rms, scale = mask_file(ns, seed, os.path.join(STIM, name))
        masks.append(dict(file=name, db=db, seed=str(seed), rms=rms, scale=scale))

    # ---- pictures the lab shows (the key picture on the instruction page, the box on the response screen) ----
    images = dict(IMAGES)
    for f in images.values():
        shutil.copyfile(os.path.join(ROOT, "stimuli", f), os.path.join(STIM, f))

    # ---- headphone check ----
    snr_pilot.STIM = STIM
    hp = snr_pilot.headphone_check(np.random.default_rng(PLAN_SEED))

    static = plan_static(ns)
    groups = {"hp": [f for t in hp for f in t["files"]], "img": list(images.values()),
              "fix": [s["file"] for s in fixed], "mask": [m["file"] for m in masks]}
    if not images:
        del groups["img"]
    for b in range(0, half, LEVELS_PER_BUNDLE):
        groups[f"s{b // LEVELS_PER_BUNDLE}"] = [s["file"] for lv in levels[b:b + LEVELS_PER_BUNDLE] for key in ("hi", "lo") for s in lv[key]]
    groups.update(extra_groups)

    cond = dict(
        design=DESIGN, version=VERSION, built=BUILT, plan_seed=PLAN_SEED,
        built_from={os.path.relpath(p, ROOT): sha256(p) for p in (LAB_SCRIPT, os.path.join(ROOT, "AGRT.py"), os.path.join(ROOT, "snr_audio.py"),
                                                                  os.path.join(ROOT, "snr_runtime.py"), LUT_JSON, os.path.join(ROOT, snr_audio_token(C["SND_TOKEN"])))},
        sound=dict(token=C["SND_TOKEN"], n_per_level=N_PER_LEVEL, levels=levels, fixed=dict(db=C["ADAPT_FIX_SNR"], samples=fixed),
                   mask=dict(db=C["MASK_NOISE_DB"], ref_rms=float(ns["MASK_REF_RMS"]), sr=int(ns["MASK_SR"]), samples=masks), **extra_sound),
        images=images,
        headphone_check=hp, bundle_groups=groups, **static)
    with open(os.path.join(OUT, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump(cond, f, indent=1)
    timeline_figure(cond, os.path.join(OUT, "timeline.png"))

    wavs = [x for x in os.listdir(STIM) if x.endswith(".wav")]
    mb = lambda fs: sum(os.path.getsize(os.path.join(STIM, x)) for x in fs) / 1e6
    n_lv = sum(len(lv["hi"]) + len(lv["lo"]) for lv in levels)
    print(f"sound grid: {steps} signed levels ({half} magnitudes, {levels[0]['db']:.3f} ... {levels[-1]['db']:.3f} dB), {N_PER_LEVEL} samples each = {n_lv} files, "
          f"{mb([s['file'] for lv in levels for k in ('hi', 'lo') for s in lv[k]]):.1f} MB")
    print(f"fixed level {C['ADAPT_FIX_SNR']:+g} dB: {len(fixed)} files, {mb([s['file'] for s in fixed]):.1f} MB;  masks: {len(masks)} files, {mb([m['file'] for m in masks]):.1f} MB;  "
          f"headphone tones: {len(hp) * 3} files, {mb(groups['hp']):.1f} MB")
    print(f"total {len(wavs)} wav files, {mb(wavs):.1f} MB in {os.path.relpath(STIM, ROOT)} (base64 bundles are 4/3 of that)")
    worst = max(abs(s["realised_db"] - s["db"]) for lv in levels for k in ("hi", "lo") for s in lv[k])
    print(f"largest |realised - requested| SNR: {worst:.1e} dB; peak-limited files: {sum(s['peak_scale'] < 1 for lv in levels for k in ('hi', 'lo') for s in lv[k])}")
    print(f"next: python online/pack_stimuli.py {DESIGN}; python online/check_pavlovia_deploy.py --pilot {DESIGN} --write-manifest")
    print(f"mirror asymmetry of the grid, largest ||x_k| - |x_(99-k)||: {max(abs(lv['db'] - lv['db_mirror']) for lv in levels):.1e} dB")


def timeline_figure(cond, path):
    """One trial on a time axis, drawn from conditions.json (so from the lab program's numbers). Figure text in English."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 160, "axes.unicode_minus": False})
    T = cond["timing"]
    t_mask = max(T["start"]) + T["dur"]; t_cue = t_mask + T["mask_dur"]; t_item = t_cue + T["cue_frame"]; t_task = t_item + T["cue_item"]
    rt = T["resp_limit"]                                        # drawn at the answer limit: the longest a trial can be
    t_fb = t_task + rt; t_blank = t_fb + T["feedback"]; t_end = t_blank + T["feedback_blank"]
    rows = [("picture", [(0, T["fix_dur"], "+", "#b0b0b0")] + [(s0, T["dur"], f"item {i + 1}", "#8e7cc3") for i, s0 in enumerate(T["start"])]
             + [(t_mask, T["mask_dur"], "mask", "#555555"), (t_cue, T["cue_frame"], "empty frame", "#dddddd"), (t_item, T["cue_item"], "cue item", "#8e7cc3"),
                (t_task, rt, f"four options, up to {rt:g} s", "#f1c232"), (t_fb, T["feedback"], "correct framed", "#93c47d"), (t_blank, T["feedback_blank"], "", "#b0b0b0")]),
            ("sound", [(s0, 0.609, "[bi] + noise", "#6fa8dc") for s0 in T["start"]] + [(t_mask, T["mask_dur"], "noise", "#555555"), (t_item, 0.609, "[bi] + noise", "#6fa8dc")]),
            ("mouse", [(t_cue, t_task - t_cue, "left button held on the centre circle", "#e69138"), (t_task, rt, "let go, move, click an option", "#c27ba0")])]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    for y, (name, bars) in enumerate(rows):
        for x0, w, lab, colr in bars:
            ax.barh(2 - y, w, left=x0, height=0.62, color=colr, edgecolor="white", lw=0.8)
            if lab and w >= 0.55:
                ax.text(x0 + w / 2, 2 - y, lab, ha="center", va="center", fontsize=6.6, color="white" if colr in ("#555555", "#8e7cc3", "#6fa8dc", "#c27ba0") else "black")
    for x0, lab, ha in ((0, "study", "left"), (t_mask, "mask", "right"), (t_cue, "cue", "left"), (t_task, "answer: the path is recorded", "left"), (t_fb, "feedback", "left")):
        ax.axvline(x0, color="#999999", lw=0.6, ls=":", ymin=0.02, ymax=0.92)
        ax.text(x0 + (0.04 if ha == "left" else -0.04), 2.52, lab, fontsize=7.8, color="#333333", ha=ha)       # "mask" sits left of its line: the two lines are 0.3 s apart
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["picture", "sound", "mouse"]); ax.set_ylim(-0.5, 2.75); ax.set_xlim(0, t_end + 0.1)
    ax.set_xticks([0, T["fix_dur"]] + [s0 + T["dur"] for s0 in T["start"]] + [t_cue, t_item, t_task, t_fb, t_blank, t_end]); ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel(f"seconds from the start of the trial (the cue item waits until the button is held; feedback follows the answer click at once; longest trial {t_end:.1f} s)")
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def snr_audio_token(token):
    import snr_audio
    return snr_audio.SPEECH_FILES[token]


if __name__ == "__main__":
    if "--timeline" in sys.argv:                      # only redraw timeline.png from the existing plan
        timeline_figure(json.load(open(os.path.join(OUT, "conditions.json"), encoding="utf-8")), os.path.join(OUT, "timeline.png"))
    else:
        main()
