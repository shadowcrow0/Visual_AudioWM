"""The mouse answer of the lab program GRTv3_ada_EN.py (RESPONSE_MODE 'mouse').

The program cannot be run where these tests run (no PsychoPy). So: (1) the per-frame logic lives in mouse_measures.py
(HoldTracker, DragAnswer, measures_to_release) and is tested directly; (2) the program's SOURCE is checked: constants
are read with ast, the block of the cue routine that waits for the held start circle is cut out of the file and run
frame by frame with stand-ins for the window, the mouse and the clocks, and savePartial() is cut out and run on a
stand-in for the experiment handler. What this cannot cover is PsychoPy itself (getPos, getPressed, Clock.addTime on
the lab machine).
"""
import ast
import csv
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mouse_measures  # noqa: E402
from mouse_measures import DragAnswer, HoldTracker  # noqa: E402

SRC = open(os.path.join(ROOT, "GRTv3_ada_EN.py"), encoding="utf-8").read()
D = 10.0 / 2 ** 0.5
POS = [(D, D), (-D, D), (-D, -D), (D, -D)]
NAMES = ["UR", "UL", "BL", "BR"]
TARGETS = dict(zip(NAMES, POS))


def const(name):
    for n in ast.walk(ast.parse(SRC)):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(n.value)
            if isinstance(t, ast.Tuple) and name in [e.id for e in t.elts]:
                return ast.literal_eval(n.value)[[e.id for e in t.elts].index(name)]
    raise AssertionError(name)


W, H, R = const("MOUSE_HIT_W"), const("MOUSE_HIT_H"), const("MOUSE_START_RADIUS")


def drag(frames, held=True, down=None):
    """Feed (x, y, down) frames at 60 Hz to a DragAnswer; stop at the answer. Returns (object, frames used)."""
    d = DragAnswer(TARGETS, W, H, held=held, down=down)
    for i, (x, y, b) in enumerate(frames):
        if d.update(x, y, (i + 1) / 60.0, bool(b)) is not None:
            return d, i + 1
    return d, len(frames)


def test_constants_and_the_instruction_text():
    assert const("RESPONSE_MODE") == "mouse" and const("MOUSE_INIT_LIMIT") == 1.0 and const("N_MOUSE_PRACTICE") == 6
    assert (W, H) == (7.0, 9.5) and "width=7.0, height=9.5" in SRC      # = fb_frame, the feedback's frame
    assert R == 0.6 and R < mouse_measures.HEAD_DIST
    text = next(ast.literal_eval(k.value) for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "instruction_normal_text"
                for k in n.value.keywords if k.arg == "text")
    assert text.count(const("KEYS_INSTRUCTION")) == 1                       # the sentence the program swaps is really in its instruction page
    new = text.replace(const("KEYS_INSTRUCTION"), const("MOUSE_INSTRUCTION"))
    for said in ("press the left mouse button on it and keep it pressed", "Keep the button pressed and move the pointer onto the option",
                 "Let the button go there, then click that option once", "The first six trials are practice"):
        assert said in new, said
    assert "pressing the key" not in new
    for needed in ("import mouse_measures", "resp_mouse = event.Mouse(win=win, visible=False)", "mouse_measures.HoldTracker(MOUSE_START_RADIUS)",
                   "mouse_measures.DragAnswer(dict(zip(NAMES, POS)), MOUSE_HIT_W, MOUSE_HIT_H, held=_hold_on and _hold.ready,",
                   "mouse_measures.measures_to_release(_mt_x, _mt_y, _mt_t, dict(zip(NAMES, POS)), chosen_slot,",
                   "savePartial(thisExp)     # every finished trial is on disk before the next one starts"):
        assert needed in SRC, needed
    assert "resp_mouse.setPos" not in SRC                                   # the program no longer moves the pointer
    assert '"mouse_measures.py"' in open(os.path.join(ROOT, "make_run_bundle.py"), encoding="utf-8").read()     # the lab bundle must carry it


def test_the_practice_trials_come_first_and_do_not_shift_any_count():
    # negative trial numbers, a plan of their own (trial_plan[-1] would be the last main trial), one more loop pass each
    for needed in ("trial_i    = -1 - N_MP", "nReps=N_TRIALS + N_MP,", "mouse_practice_plan[trial_i + N_MP] if trial_i < 0 else trial_plan[trial_i]",
                   "phase = ('practice_mouse' if trial_i < 0        else", "if n_done == 0 and N_MP > 0:", "N_MP       = N_MOUSE_PRACTICE if RESPONSE_MODE == 'mouse' else 0"):
        assert needed in SRC, needed
    # Psi is told nothing in practice: the update is guarded by is_adapt, which practice_mouse is not
    assert "is_adapt    = phase.startswith('adapt')" in SRC and "if is_adapt and chosen_item is not None:" in SRC
    assert not "practice_mouse".startswith("adapt")


def test_hold_tracker():
    h = HoldTracker(R)
    assert h.update(3, 0, True, False, 0.1) is False and h.ignored == 1          # a press off the circle starts nothing ...
    assert h.update(0, 0, True, False, 0.2) is False                             # ... also when the pointer is then moved onto it
    assert h.update(0, 0, False, False, 0.3) is False
    assert h.update(0.2, 0.1, True, False, 0.4) is True and h.press_t == 0.4     # pressed on the circle
    assert h.update(2, 0, True, False, 0.5) is False and h.broken == 0           # off the circle before the cue item: not ready, not counted
    assert h.update(0, 0.5, True, False, 0.6) is True and h.ok
    assert h.update(0, 0.5, True, True, 0.7) is True
    assert h.update(0, 1.0, True, True, 0.8) is False and h.broken == 1          # left the circle while the cue item is on
    assert h.update(0, 0, True, True, 0.9) is True and not h.ok                  # back on it: ready, but the hold was broken
    h2 = HoldTracker(R)
    h2.update(0, 0, True, False, 0.0); h2.update(0, 0, True, True, 0.1)
    assert h2.update(0, 0, False, True, 0.2) is False and h2.broken == 1         # let go while the cue item is on
    assert h2.update(0, 0, True, True, 0.3) is True and h2.press_t == 0.0        # pressed again: ready, the first press time is kept


def test_drag_release_then_click_is_the_answer():
    path = [(0, 0, 1)] * 5 + [(k / 10 * -D, k / 10 * D, 1) for k in range(1, 11)] + [(-D, D, 0)] * 6 + [(-D, D, 1)]
    d, n = drag(path)
    assert d.answer == "UL" and n == len(path)
    assert d.release_slot == "UL" and abs(d.release_t - 16 / 60.0) < 1e-9 and d.releases == 1 and d.clicks_outside == 0
    assert d.drag_ok(True) and not d.drag_ok(False)
    x, y, t = [p[0] for p in path], [p[1] for p in path], [(i + 1) / 60.0 for i in range(len(path))]
    m, end, confirm = mouse_measures.measures_to_release(x, y, t, TARGETS, "UL", d.release_t, d.release_slot)
    assert end == "release" and abs(confirm - 6 / 60.0) < 1e-9
    assert m["init_slot"] == "UL" and m["changed_mind"] == 0 and m["MAD"] < 1e-9 and 0.05 < m["init_time"] < 0.15
    assert abs(m["rt"] - 16 / 60.0) < 1e-9 and m["pause_time"] == 0                # the stand on the option before the click is not in the measures
    whole = mouse_measures.measures(x, y, t, TARGETS, "UL")
    assert abs(whole["rt"] - len(path) / 60.0) < 1e-9
    # no release on an option -> measured to the click; no answer -> to the limit
    assert mouse_measures.measures_to_release(x, y, t, TARGETS, "UL", None, None)[1:] == ("click", None)
    assert mouse_measures.measures_to_release(x, y, t, TARGETS, None, d.release_t, "UL")[1:] == ("limit", None)


def test_what_is_not_an_answer():
    # the held button over an option is not an answer: it has to be let go and pressed again
    d, _ = drag([(D, D, 1)] * 6)
    assert d.answer is None and d.release_t is None
    # let go on the way (on no option): no answer, drag not ok; the later click on an option is the answer
    d, _ = drag([(0, 0, 1), (2, 2, 1), (2, 2, 0), (D, D, 0), (D, D, 1)])
    assert d.answer == "UR" and d.release_slot is None and d.release_t is not None and not d.drag_ok(True)
    # a click on no option is counted and ignored
    d, _ = drag([(0, 0, 1), (0, 0, 0), (0, 0, 1), (0, 0, 0), (D, -D, 1)])
    assert d.answer == "BR" and d.clicks_outside == 1 and d.releases == 1
    # the button was not held when the options appeared: nothing is a "release", a click on an option still answers
    d, _ = drag([(0, 0, 0), (-D, -D, 0), (-D, -D, 1)], held=False)
    assert d.answer == "BL" and d.releases == 0 and d.release_t is None and not d.drag_ok(False)
    # ... and a button that is down without having been held on the circle has to come up first
    d, _ = drag([(D, D, 1), (D, D, 1)], held=False, down=True)
    assert d.answer is None
    # the edge of the box: inside just short of half the width / height, outside just beyond
    assert drag([(0, 0, 0), (D - W / 2 + 0.01, D + H / 2 - 0.01, 1)], held=False)[0].answer == "UR"
    assert drag([(0, 0, 0), (D - W / 2 - 0.01, D, 1)], held=False)[0].answer is None
    # the four boxes do not overlap, none contains the centre, and the start circle touches none
    for a in range(4):
        assert abs(POS[a][0]) - W / 2 > R and abs(POS[a][1]) - H / 2 > R


# ---- the cue routine's wait for the held start circle, run from the program's source ----
HEAD = "            if _hold_on:\n                _mp = resp_mouse.getPos()\n"
TAIL = "            # update/draw components on each frame\n            \n            # *Cue* updates\n"


class World:
    """One simulated clock for everything; win.flip() is the only thing that makes time pass (1/60 s)."""

    def __init__(self, mouse_at):
        self.now, self.off, self.mouse_at, self.flips, self.drawn = 0.0, 0.0, mouse_at, 0, []
        w = self

        class Clock:
            def getTime(self):
                return w.now

        class Routine:
            def getTime(self):
                return w.now - w.off

            def addTime(self, v):                # the program's own use: addTime(-2.0) "subtracts the expected duration"
                w.off -= v

        class Win:
            def flip(self):
                w.now += 1 / 60.0
                w.flips += 1

            def getFutureFlipTime(self, clock=None):
                return (clock.getTime() if clock is not None else w.now) + 1 / 60.0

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

        self.ns = dict(resp_mouse=Mouse(), win=Win(), routineTimer=Routine(), _hold_clock=Clock(), defaultKeyboard=Keys(),
                       start_circle=Stim("circle"), hold_hint=Stim("hint"), frameTolerance=0.001, _hold_on=True, _hold_gate=False, _hold_wait=0.0,
                       _hold=HoldTracker(R), MOUSE_HOLD_HINT_SEC=const("MOUSE_HOLD_HINT_SEC"), endExperiment=None, thisExp=None)


def cue_block():
    assert SRC.count(HEAD) == 1
    a = SRC.index(HEAD)
    body = SRC[a:SRC.index(TAIL, a)]
    names = "_mp, _w0, _hold_gate, _hold_wait, t, tThisFlip, tThisFlipGlobal"
    return compile("def frame():\n    global " + names + "\n" + textwrap.indent(textwrap.dedent(body), "    "), "GRTv3_ada_EN.py cue routine", "exec")


def run_cue(mouse_at, seconds=2.0):
    """The cue routine's frame loop around the block: runs until the routine's clock reads `seconds`."""
    w = World(mouse_at)
    exec(cue_block(), w.ns)
    rt = w.ns["routineTimer"]
    while rt.getTime() < seconds:
        w.ns["t"] = rt.getTime()
        w.ns["tThisFlip"] = w.ns["win"].getFutureFlipTime(clock=rt)
        w.ns["frame"]()
        w.ns["win"].flip()
    return w


def test_cue_item_on_time_when_the_button_is_held():
    w = run_cue(lambda now: (0.0, 0.0, 1 if now >= 0.5 else 0))
    assert w.ns["_hold_gate"] is True and w.ns["_hold_wait"] == 0.0 and abs(w.now - 2.0) < 0.02
    assert w.ns["_hold"].ok and abs(w.ns["_hold"].press_t - 0.5) < 0.02
    assert not [d for d in w.drawn if d[1] == "hint"] and len([d for d in w.drawn if d[1] == "circle"]) >= 119


def test_cue_item_waits_for_the_hold_and_the_clock_stands_still():
    # the button is pressed on the circle only at 5.0 s: the cue item was due at 1.0 s
    w = run_cue(lambda now: (0.0, 0.0, 1 if now >= 5.0 else 0))
    assert w.ns["_hold_gate"] is True and abs(w.ns["_hold_wait"] - 4.0) < 0.04
    assert abs(w.now - 6.0) < 0.05                                  # 1 s frame + 4 s wait + 1 s cue item: the routine's own 2 s are intact
    hint = [d[0] for d in w.drawn if d[1] == "hint"]
    assert hint and abs(min(hint) - (1.0 + const("MOUSE_HOLD_HINT_SEC"))) < 0.05 and max(hint) < 5.05
    # a press off the circle does not let the cue item through
    w = run_cue(lambda now: ((3.0, 0.0, 1) if now < 3.0 else (0.0, 0.0, 0) if now < 3.5 else (0.0, 0.0, 1)))
    assert abs(w.ns["_hold_wait"] - 2.5) < 0.04 and w.ns["_hold"].ignored == 1
    # let go during the cue item: counted, the routine goes on
    w = run_cue(lambda now: (0.0, 0.0, 1 if (0.5 <= now < 1.5) else 0))
    assert w.ns["_hold"].broken == 1 and not w.ns["_hold"].ok and abs(w.now - 2.0) < 0.02


# ---- savePartial(), run from the program's source on a stand-in experiment handler ----
def test_every_trial_is_written_to_the_partial_file(tmp_path):
    fn = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "savePartial")
    ns = {"os": os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "savePartial", "exec"), ns)

    class Exp:
        dataFileName = str(tmp_path / "P01_GRT")
        extraInfo = {"participant": "P01", "session": "001"}
        entries = []

    for i in range(3):
        Exp.entries.append({"trial_i": i - 1, "phase": "practice_mouse" if i == 0 else "adapt_col", **({"mt_x": "[0, 1.5]"} if i else {})})
        ns["savePartial"](Exp)
        rows = list(csv.DictReader(open(Exp.dataFileName + "_partial.csv", encoding="utf-8-sig")))
        assert len(rows) == i + 1 and rows[-1]["trial_i"] == str(i - 1) and rows[0]["participant"] == "P01"
        assert not os.path.exists(Exp.dataFileName + "_partial.csv.tmp")
    assert rows[0]["mt_x"] == "" and rows[2]["mt_x"] == "[0, 1.5]"           # a column that appears later is there for every row
    Exp.dataFileName = str(tmp_path / "no_such_folder" / "x")               # a failure is reported, never raised
    ns["savePartial"](Exp)
    assert "os.remove(filename + '_partial.csv')" in SRC                    # saveData() removes it once the complete file exists
