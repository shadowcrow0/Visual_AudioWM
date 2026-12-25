"""The no-cue lab program GRTv3_nocue_EN.py (a copy of GRTv3_ada_EN.py without the cue; DECISIONS 46).

The program cannot be run where these tests run (no PsychoPy), so, as in test_grt_mouse_lab.py, its SOURCE is
checked: constants and texts are read with ast, and the blocks that differ from GRTv3_ada_EN.py (the plan, the wait
for the held start circle, the corner -> item mapping, the scoring, the Psi update, the feedback) are cut out of the
file and run with stand-ins for the window, the mouse, the clocks and the experiment handler. What this cannot cover
is PsychoPy itself: what the screen looks like, getPos / getPressed on the lab machine, the sound's timing.
"""
import ast
import builtins
import collections
import os
import py_compile
import subprocess
import sys
import textwrap

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mouse_measures import DragAnswer, HoldTracker  # noqa: E402

FILE = os.path.join(ROOT, "GRTv3_nocue_EN.py")
SRC = open(FILE, encoding="utf-8").read()
ADA = open(os.path.join(ROOT, "GRTv3_ada_EN.py"), encoding="utf-8").read()
TREE = ast.parse(SRC)
D = 10.0 / 2 ** 0.5
POS = [(D, D), (-D, D), (-D, -D), (D, -D)]
NAMES = ["UR", "UL", "BL", "BR"]


def const(name, tree=TREE):
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(n.value)
            if isinstance(t, ast.Tuple) and name in [getattr(e, "id", None) for e in t.elts]:
                return ast.literal_eval(n.value)[[e.id for e in t.elts].index(name)]
    raise AssertionError(name)


def component(name):
    """Keyword arguments of `name = visual.X(...)` that are plain values (what the online generator can read)."""
    for n in ast.walk(TREE):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name and isinstance(n.value, ast.Call):
            kw = {}
            for k in n.value.keywords:
                try:
                    kw[k.arg] = eval(compile(ast.Expression(k.value), FILE, "eval"), {"__builtins__": {}}, {})     # as the online generator reads them
                except Exception:
                    pass
            return kw
    raise AssertionError(name)


def block(start, end):
    """The source between two lines that each occur exactly once, dedented (start included, end excluded)."""
    assert SRC.count(start) == 1, start
    a = SRC.index(start)
    assert end in SRC[a:], end
    return textwrap.dedent(SRC[a:SRC.index(end, a + len(start))])


W, H, R = const("MOUSE_HIT_W"), const("MOUSE_HIT_H"), const("MOUSE_START_RADIUS")
INSTR = component("instruction_normal_text")["text"]


# ---- (a) the file, and that it is a program of its own next to the original ----
# (That GRTv3_ada_EN.py was left byte-identical when this file was made was checked once, with git, on 2026-12-24;
# a test comparing it with the last commit would fail every time the original is legitimately edited.)
def test_the_file_compiles_and_is_a_program_of_its_own(tmp_path):
    py_compile.compile(FILE, cfile=str(tmp_path / "x.pyc"), doraise=True)
    assert const("expName") == "GRTv3_nocue" and const("expName", ast.parse(ADA)) == "GRTv3_ada"


def _names(tree):
    """(names read, names bound) anywhere in the file."""
    read, bound = set(), set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (read if isinstance(n.ctx, ast.Load) else bound).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return read, bound


def test_nothing_that_was_removed_is_still_used():
    read, bound = _names(TREE)
    for gone in ("Cue", "BOX", "UL", "UR", "BL", "BR", "vUL", "vUR", "vBL", "vBR", "cue", "POS_TXT", "POS_COL", "GAP", "cue_posx", "cue_posy"):
        assert gone not in read and gone not in bound, gone
    # a name that is read but bound nowhere would be a NameError on the lab machine: none beyond those of the original
    # (the original's own: the trial loop's parameters, which PsychoPy puts into globals())
    old_read, old_bound = _names(ast.parse(ADA))
    assert (read - bound) <= (old_read - old_bound), sorted((read - bound) - (old_read - old_bound))


# ---- constants, texts, and the components the online generator reads by name ----
def test_constants_texts_and_components():
    assert const("RESPONSE_MODE") == "mouse" and const("MOUSE_INIT_LIMIT") is None and const("N_MOUSE_PRACTICE") == 6
    assert (const("N_ADAPT_COL"), const("N_ADAPT_SND"), const("N_PRACTICE"), const("N_PER_CELL"), const("BLOCK_SIZE")) == (72, 72, 15, 36, 144)
    # the click box = the visible empty frame = the feedback's frame = a study square
    fr = component("frameUR")
    assert (W, H) == (4.0, 4.0) == (fr["width"], fr["height"]) == (component("fb_frame")["width"], component("fb_frame")["height"])
    assert component("colorUR")["width"] == 4 and fr["lineWidth"] == 1.0 and fr["fillColor"] is None and fr["lineColor"] == "white"
    assert [component("frame" + n)["name"] for n in NAMES] == ["frame" + n for n in NAMES]
    assert "    FRAMES = [frameUR, frameUL, frameBL, frameBR]" in SRC             # the order of POS / NAMES
    for kept in ("Fixation", "colorUR", "fb_frame", "adapt_text", "instruction_normal_text", "instruction_key_img", "targetC"):
        assert component(kept), kept
    assert component("fb_frame")["lineWidth"] == 4.0 and component("adapt_text")["pos"] == (0, 0)
    for a in range(4):                                                         # the frames do not reach the start circle
        assert abs(POS[a][0]) - W / 2 > R and abs(POS[a][1]) - H / 2 > R
    # the instruction page: the sentence the program swaps is really in it; both versions say what to do
    keys, mouse = const("KEYS_INSTRUCTION"), const("MOUSE_INSTRUCTION")
    assert INSTR.count(keys) == 1 and "instruction_normal_text.text = instruction_normal_text.text.replace(KEYS_INSTRUCTION, MOUSE_INSTRUCTION)" in SRC
    for said in ("an empty frame appears in each corner", "Choose the corner where this item appeared before by pressing the key"):
        assert said in INSTR, said
    new = INSTR.replace(keys, mouse)
    for said in ("press the left mouse button on it and keep it pressed", "an empty frame appears in each corner",
                 "move the pointer onto the frame at the corner where this item appeared before",
                 "Let the button go there, then click that frame once", "The first six trials are practice",
                 "the correct corner is framed after each answer"):
        assert said in new, said
    for old in ("pressing the key", "option", "A frame will then appear at one of the corners", "Start moving as soon as"):
        assert old not in new, old
    assert "option" not in const("MOUSE_HOLD_TEXT") + const("MOUSE_DRAG_TEXT")
    assert "'\\nThe correct corner is framed.'" in SRC and "The correct corner is still " in SRC and "The correct option" not in SRC
    # what is still the original's
    for needed in ("import mouse_measures", "mouse_measures.HoldTracker(MOUSE_START_RADIUS)",
                   "mouse_measures.DragAnswer(dict(zip(NAMES, POS)), MOUSE_HIT_W, MOUSE_HIT_H, held=_hold_on and _hold.ready,",
                   "mouse_measures.measures_to_release(_mt_x, _mt_y, _mt_t, dict(zip(NAMES, POS)), chosen_slot,",
                   "savePartial(thisExp)     # every finished trial is on disk before the next one starts",
                   "thisExp.addData('procedure',     'no_cue')", "components=FRAMES + [targetC, targetAudi, key_resp_2],"):
        assert needed in SRC, needed
    assert "resp_mouse.setPos" not in SRC


# ---- (b) the plan, run from the source ----
def run_plan(seed=1):
    class Text:
        text = INSTR

    ns = dict(np=np, rng=np.random.default_rng(seed), instruction_normal_text=Text())
    exec(compile(block("    N_PER_CELL = 36", "    practice_correct = 0\n"), "GRTv3_nocue_EN.py plan", "exec"), ns)
    return ns


def test_the_plan_has_no_invalid_trials_and_fills_every_cell_evenly():
    ns = run_plan()
    assert (ns["N_MP"], ns["N_ADAPT_COL"], ns["N_ADAPT_SND"], ns["N_PRACTICE"], ns["N_MAIN"]) == (6, 72, 72, 15, 576)
    assert ns["N_TRIALS"] == 72 + 72 + 15 + 576 == len(ns["trial_plan"]) and len(ns["mouse_practice_plan"]) == 6 and ns["trial_i"] == -7
    assert ns["n_blocks"] == 4 and ns["N_PRE"] == 159
    everything = ns["mouse_practice_plan"] + ns["trial_plan"]
    assert all(valid == 1 and rel == 0 for valid, _, rel, _ in everything)
    main = ns["main_plan"]
    assert collections.Counter((it, sp) for _, it, _, sp in main) == {(it, sp): 36 for it in range(4) for sp in range(4)}
    for b in range(4):
        part = main[b * 144:(b + 1) * 144]
        assert collections.Counter((it, sp) for _, it, _, sp in part) == {(it, sp): 9 for it in range(4) for sp in range(4)}
    practice = ns["practice_plan"]
    assert len(practice) == 15 == len(set(practice)) and all(it in range(4) and sp in range(4) for _, it, _, sp in practice)
    # calibration and mouse practice: the item is decided by Psi on the trial (None here), the serial positions are balanced
    assert all(it is None for _, it, _, _ in ns["adapt_plan"] + ns["mouse_practice_plan"])
    assert collections.Counter(sp for _, _, _, sp in ns["adapt_plan"][:72]) == {0: 18, 1: 18, 2: 18, 3: 18}
    assert run_plan(2)["main_plan"] != main                                    # shuffled anew every session
    assert ns["instruction_normal_text"].text == INSTR.replace(ns["KEYS_INSTRUCTION"], ns["MOUSE_INSTRUCTION"])


# ---- (c) the wait for the held start circle, run from the source ----
class World:
    """One simulated clock; win.flip() is the only thing that makes time pass (1/60 s)."""

    def __init__(self, mouse_at, hold_on=True):
        self.now, self.mouse_at, self.flips, self.drawn = 0.0, mouse_at, 0, []
        w = self

        class Clock:
            def getTime(self):
                return w.now

        class Win:
            def flip(self):
                w.now += 1 / 60.0
                w.flips += 1

        class Mouse:
            def getPos(self):
                return w.mouse_at(w.now)[:2]

            def getPressed(self):
                return [w.mouse_at(w.now)[2], 0, 0]

        class Stim:
            def __init__(self, name):
                self.name = name

            def draw(self):
                w.drawn.append((round(w.now, 4), self.name))

        class Keys:
            def getKeys(self, keyList=None):
                return []

        self.ns = dict(resp_mouse=Mouse(), win=Win(), _hold_clock=Clock(), defaultKeyboard=Keys(), start_circle=Stim("circle"),
                       hold_hint=Stim("hint"), _hold_on=hold_on, _hold_gate=False, _hold_wait=0.0, _hold=HoldTracker(R),
                       MOUSE_HOLD_HINT_SEC=const("MOUSE_HOLD_HINT_SEC"), endExperiment=None, thisExp=None)


def run_gate(mouse_at, hold_on=True):
    body = block("        if _hold_on:\n            _mp = resp_mouse.getPos()\n", '        # --- Ending Routine "ready" ---\n')
    code = "def gate():\n    global _mp, _w0, _hold_gate, _hold_wait\n" + textwrap.indent(body, "    ")
    w = World(mouse_at, hold_on)
    exec(compile(code, "GRTv3_nocue_EN.py ready routine", "exec"), w.ns)
    w.ns["gate"]()
    return w


def test_the_response_screen_waits_until_the_button_is_held_on_the_circle():
    # pressed on the circle at 5.0 s: the circle is alone on the screen until then, the hint comes after 3 s
    w = run_gate(lambda now: (0.0, 0.0, 1 if now >= 5.0 else 0))
    assert w.ns["_hold_gate"] is True and abs(w.ns["_hold_wait"] - 5.0) < 0.04 and abs(w.now - 5.0) < 0.04
    assert w.ns["_hold"].ready and w.ns["_hold"].ok and abs(w.ns["_hold"].press_t - 5.0) < 0.04
    assert {d[1] for d in w.drawn} == {"circle", "hint"} and len([d for d in w.drawn if d[1] == "circle"]) == w.flips >= 299
    hint = [d[0] for d in w.drawn if d[1] == "hint"]
    assert abs(min(hint) - const("MOUSE_HOLD_HINT_SEC")) < 0.05 and max(hint) < 5.05
    # a press off the circle starts nothing, also when the pointer is then moved onto the circle
    w = run_gate(lambda now: ((3.0, 0.0, 1) if now < 2.0 else (0.0, 0.0, 1) if now < 3.0 else (0.0, 0.0, 0) if now < 3.5 else (0.0, 0.0, 1)))
    assert abs(w.ns["_hold_wait"] - 3.5) < 0.04 and w.ns["_hold"].ignored == 1
    # a button already held on the centre: the response screen comes at once, the circle is never drawn
    w = run_gate(lambda now: (0.1, 0.1, 1))
    assert w.ns["_hold_gate"] is True and w.ns["_hold_wait"] == 0.0 and w.flips == 0 and not w.drawn
    # the hold is then the start of the drag: let go on a frame, click it, that frame is the answer
    d = DragAnswer(dict(zip(NAMES, POS)), W, H, held=w.ns["_hold_on"] and w.ns["_hold"].ready, down=w.ns["_hold_on"] and w.ns["_hold"].prev_down)
    path = [(0, 0, 1)] * 3 + [(-D * k / 10, D * k / 10, 1) for k in range(1, 11)] + [(-D, D, 0)] * 4 + [(-D, D, 1)]
    got = [d.update(x, y, (i + 1) / 60.0, bool(b)) for i, (x, y, b) in enumerate(path)]
    assert got[-1] == "UL" and got[:-1] == [None] * (len(path) - 1) and d.release_slot == "UL" and d.drag_ok(True)
    # the edge of a frame: 2 deg from its centre
    e = DragAnswer(dict(zip(NAMES, POS)), W, H, held=False)
    assert e.slot_at(D + 1.99, D - 1.99) == "UR" and e.slot_at(D + 2.01, D) is None and e.slot_at(0, 0) is None


def test_with_the_key_answer_there_is_no_circle_and_no_wait():
    w = run_gate(lambda now: (0.0, 0.0, 0), hold_on=False)
    assert w.ns["_hold_gate"] is False and w.ns["_hold_wait"] == 0.0 and w.flips == 0 and not w.drawn
    # the block between the mask and the response screen has no frame loop of its own and shows no cue
    ready = block('        # --- Routine "ready": what is left of the cue routine', '        # --- Prepare to start Routine "task" ---\n')
    assert "while continueRoutine" not in ready and "setAutoDraw" not in ready and ready.count("win.flip()") == 1
    assert "targetC.setPos(PROBE_POS)" in ready and "PROBE_POS = (0.0, 0.0); POS_cue = POS[cue_idx]" in ready and "routineTimer.reset()" in ready


# ---- (d) a corner stands for the item studied there: mapping, scoring, Psi, feedback ----
class Exp:
    def __init__(self):
        self.row = {}

    def addData(self, k, v):
        self.row[k] = v


class Frame:
    def __init__(self, name, log):
        self.name, self.log, self.pos = name, log, None

    def setPos(self, p):
        self.pos = tuple(p)

    def draw(self):
        self.log.append(self.name if self.pos is None or self.name != "fb_frame" else ("fb_frame", self.pos))


def answer(quad_content, target_item, slot=None, key=None, mode="mouse"):
    """Run the program's own lines for one answer; returns the namespace."""
    log = []

    class Keys:
        keys = key or []
        rt = 0.9

    class Mouse:
        def setVisible(self, v):
            pass

    ns = dict(quad_content=list(quad_content), POS=POS, FRAMES=[Frame("frame" + n, log) for n in NAMES], target_item=target_item,
              cued_item=target_item ^ 0, key_resp_2=Keys(), RESPONSE_MODE=mode, resp_mouse=Mouse(), _mouse_slot=slot, log=log)
    exec(compile(block("        opt_perm = [int(x) for x in quad_content]\n", "        # create starting attributes for key_resp_2\n"), "prepare", "exec"), ns)
    exec(compile(block("        KEY_TO_SLOT = {'i': 'UL', 'o': 'UR', 'k': 'BL', 'l': 'BR'}\n", "        thisExp.addData('opt_perm',     str(opt_perm))\n"), "score", "exec"), ns)
    return ns


def test_a_chosen_corner_is_scored_as_the_item_studied_there():
    quad = [2, 0, 3, 1]                                  # studied at UR, UL, BL, BR
    for target in range(4):
        for k, slot in enumerate(NAMES):
            ns = answer(quad, target, slot=slot)
            assert ns["opt_perm"] == quad and [f.pos for f in ns["FRAMES"]] == POS
            assert (ns["UR_item"], ns["UL_item"], ns["BL_item"], ns["BR_item"]) == tuple(quad)
            assert ns["chosen_slot"] == slot and ns["chosen_item"] == quad[k]
            assert ns["is_correct"] == (quad[k] == target) and ns["outcome"] == ("correct" if quad[k] == target else "other")
            assert ns["err_rel"] == (None if quad[k] == target else quad[k] ^ target)      # 1 colour only, 2 sound only, 3 both
    ns = answer(quad, 3, key="i", mode="keys")           # i = upper left, where item 0 was studied
    assert ns["chosen_slot"] == "UL" and ns["chosen_item"] == 0 and ns["outcome"] == "other" and ns["err_rel"] == 3
    assert answer(quad, 3, mode="keys")["outcome"] == "noresp"
    assert "outcome = 'intrusion'" in SRC                # the line is still there; it cannot be reached: cued_item is target_item


def calibration(quad, phase, adapt_x, target_item, slot):
    ns = answer(quad, target_item, slot=slot)

    class Psi:
        def __init__(self):
            self.got = []

        def update(self, r):
            self.got.append(r)

    class Agrt:
        _psi1, _psi2 = Psi(), Psi()

    ns.update(is_adapt=True, phase=phase, adapt_x=adapt_x, agrt=Agrt(), thisExp=Exp())
    exec(compile(block("        if is_adapt and chosen_item is not None:\n", "        if is_adapt:\n"), "psi", "exec"), ns)
    return ns


def test_in_calibration_either_of_the_two_matching_corners_is_correct():
    quad = [2, 0, 3, 1]
    # colour block, Psi proposed x > 0: the probe has colour bit 1 (items 1 and 3: studied at BR and BL)
    res = {s: calibration(quad, "adapt_col", 3.0, 1, s) for s in NAMES}
    assert {s: r["adapt_corr"] for s, r in res.items()} == {"UR": 0, "UL": 0, "BL": 1, "BR": 1}
    assert all(r["agrt"]._psi1.got == [r["chosen_item"] & 1] and r["agrt"]._psi2.got == [] for r in res.values())
    assert res["BL"]["outcome"] == "correct" and res["BL"]["is_correct"] is True and res["UR"]["outcome"] == "other"
    # sound block, x > 0: the probe is [bi] = syllable bit 0 (items 0 and 1: studied at UL and BR)
    res = {s: calibration(quad, "adapt_snd", 4.0, 0, s) for s in NAMES}
    assert {s: r["adapt_corr"] for s, r in res.items()} == {"UR": 0, "UL": 1, "BL": 0, "BR": 1}
    assert all(r["agrt"]._psi2.got == [1 if (r["chosen_item"] >> 1) == 0 else 0] for r in res.values())


def test_feedback_frames_the_correct_corners_and_does_not_draw_the_probe():
    quad = [2, 0, 3, 1]
    ns = answer(quad, 1, slot="UR")
    log = ns["log"]
    fb = Frame("fb_frame", log)
    fb.pos = (0, 0)

    class Text:
        text = ""

        def draw(self):
            log.append("adapt_text")

    class Win:
        def flip(self):
            log.append("flip")

    class Core:
        @staticmethod
        def wait(s):
            pass

    ns.update(phase="adapt_col", FEEDBACK_PRE_MAIN=True, fb_frame=fb, adapt_text=Text(), win=Win(), core=Core(), _mouse_notes=[],
              FEEDBACK_SEC=1.5, is_correct=False)
    code = block("        if phase != 'main' and FEEDBACK_PRE_MAIN:\n", "        elif _mouse_notes:")
    assert "targetC" not in code and "for _st in FRAMES:" in code
    exec(compile(code, "feedback", "exec"), ns)
    first = log[:log.index("flip")]
    assert first[:4] == ["frame" + n for n in NAMES]                       # the four empty frames
    assert sorted(x[1] for x in first if isinstance(x, tuple)) == sorted([POS[2], POS[3]])   # colour bit 1 was studied at BL and BR
    assert first[-1] == "adapt_text" and ns["adapt_text"].text == "Wrong\nThe correct corner is framed."
    # practice (after calibration): one corner only
    log.clear()
    ns.update(phase="practice", is_correct=True)
    exec(compile(code, "feedback", "exec"), ns)
    assert [x[1] for x in log if isinstance(x, tuple)] == [POS[3]] and ns["adapt_text"].text.startswith("Correct")


def test_the_data_row_says_no_cue_and_keeps_the_columns_of_the_original():
    ready = block('        # --- Ending Routine "ready" ---\n', '        # --- Prepare to start Routine "task" ---\n')
    cols = [l.split("'")[1] for l in ready.split("\n") if l.startswith("thisExp.addData(")]
    assert cols == ["ready.stopped", "procedure", "cue_valid", "relation", "relation_name", "target_item", "cued_item", "target_quad",
                    "cue_idx", "cue_color", "cue_audi", "target_snr", "cued_snr", "POS_cue", "target_pos"]
    a = ADA.index("        # Run 'End Routine' code from code\n")
    old = [l.split("'")[1] for l in ADA[a:ADA.index("        targetAudi.pause()", a)].split("\n") if l.strip().startswith("thisExp.addData(")]
    assert set(old) <= set(cols)
    # the probe's sound is played on the response screen and stopped with the answer
    task = block("        # --- Run Routine \"task\" ---\n", "        # Run 'End Routine' code from recog\n")
    assert task.count("targetAudi.play(when=win)") == 1 and "targetAudi.pause()" in task and "while continueRoutine:\n" in task
