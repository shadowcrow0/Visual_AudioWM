"""The mouse answer of the lab program GRTv3_ada_EN.py (RESPONSE_MODE 'mouse').

The program cannot be run where these tests run (no PsychoPy), so the tests work on its SOURCE: the constants are read
with ast, and the block of the frame loop that samples the pointer and decides when a click is an answer is cut out of
the file and executed here, frame by frame, with stand-ins for the mouse and the response clock. What this covers is
the logic of that block; what it cannot cover is PsychoPy itself (setPos, getPos, getPressed on the lab machine).
"""
import ast
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mouse_measures  # noqa: E402

SRC = open(os.path.join(ROOT, "GRTv3_ada_EN.py"), encoding="utf-8").read()
HEAD = "            if key_resp_2.status == STARTED and not waitOnFlip and RESPONSE_MODE == 'mouse':\n"
TAIL = "            elif key_resp_2.status == STARTED and not waitOnFlip:\n"
D = 10.0 / 2 ** 0.5
POS = [(D, D), (-D, D), (-D, -D), (D, -D)]
NAMES = ["UR", "UL", "BL", "BR"]


def const(name):
    for n in ast.walk(ast.parse(SRC)):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(n.value)
            if isinstance(t, ast.Tuple) and name in [e.id for e in t.elts]:
                return ast.literal_eval(n.value)[[e.id for e in t.elts].index(name)]
    raise AssertionError(name)


def block():
    assert SRC.count(HEAD) == 1 and SRC.count(TAIL) == 1
    body = SRC[SRC.index(HEAD) + len(HEAD):SRC.index(TAIL)]
    return compile(textwrap.dedent(body), "GRTv3_ada_EN.py frame loop", "exec")


class Mouse:
    def __init__(self, frames):
        self.frames, self.i = frames, -1

    def getPos(self):
        self.i += 1
        return self.frames[self.i][:2]

    def getPressed(self):
        return [self.frames[self.i][2], 0, 0]


class Key:
    keys, rt, duration = [], [], "unset"

    class clock:
        t = 0.0

        @classmethod
        def getTime(cls):
            cls.t += 1 / 60.0
            return cls.t


def run(frames):
    """Run the block once per frame until it ends the routine. Returns the namespace."""
    Key.keys, Key.rt, Key.clock.t = [], [], 0.0
    ns = dict(resp_mouse=Mouse(frames), key_resp_2=Key, NAMES=NAMES, POS=POS, MOUSE_HIT_W=const("MOUSE_HIT_W"), MOUSE_HIT_H=const("MOUSE_HIT_H"),
              _mt_x=[], _mt_y=[], _mt_t=[], _mouse_slot=None, _mt_out=0, _mouse_prev=True, continueRoutine=True)
    code = block()
    for _ in frames:
        exec(code, ns)
        if not ns["continueRoutine"]:
            break
    return ns


def test_constants_and_the_instruction_text():
    assert const("RESPONSE_MODE") == "mouse" and const("MOUSE_INIT_LIMIT") == 1.0
    assert (const("MOUSE_HIT_W"), const("MOUSE_HIT_H")) == (7.0, 9.5) and "width=7.0, height=9.5" in SRC      # = fb_frame, the feedback's frame
    text = next(ast.literal_eval(k.value) for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "instruction_normal_text"
                for k in n.value.keywords if k.arg == "text")
    assert text.count(const("KEYS_INSTRUCTION")) == 1                       # the sentence the program swaps is really in its instruction page
    new = text.replace(const("KEYS_INSTRUCTION"), const("MOUSE_INSTRUCTION"))
    assert "pressing the key" not in new and "click it with the left mouse button" in new and "the mouse pointer appears in the middle" in new
    for needed in ("import mouse_measures", "win.callOnFlip(resp_mouse.setPos, (0, 0))", "resp_mouse = event.Mouse(win=win, visible=False)",
                   "mouse_measures.measures(_mt_x, _mt_y, _mt_t, dict(zip(NAMES, POS)), chosen_slot)"):
        assert needed in SRC, needed
    assert '"mouse_measures.py"' in open(os.path.join(ROOT, "make_run_bundle.py"), encoding="utf-8").read()     # the lab bundle must carry it


def test_a_click_on_an_option_is_the_answer_and_every_frame_is_sampled():
    path = [(0, 0, 0)] * 5 + [(k / 10 * -D, k / 10 * D, 0) for k in range(1, 11)] + [(-D, D, 1)]
    ns = run(path)
    assert ns["_mouse_slot"] == "UL" and ns["continueRoutine"] is False and Key.keys == "mouse" and Key.duration is None
    assert len(ns["_mt_x"]) == len(path) == len(ns["_mt_t"]) and abs(Key.rt - len(path) / 60.0) < 1e-9
    m = mouse_measures.measures(ns["_mt_x"], ns["_mt_y"], ns["_mt_t"], dict(zip(NAMES, POS)), ns["_mouse_slot"])
    assert m["init_slot"] == "UL" and m["changed_mind"] == 0 and m["MAD"] < 1e-9 and 0.05 < m["init_time"] < 0.15


def test_clicks_that_are_not_answers():
    # a button already down when the options appear is not an answer, even over an option: it has to be released first
    held = [(D, D, 1)] * 4 + [(D, D, 0)] + [(D, D, 1)]
    ns = run(held)
    assert ns["_mouse_slot"] == "UR" and len(ns["_mt_x"]) == 6
    # a click on the centre (no option there) is counted and ignored; holding the button into an option is not an answer either
    drag = [(0, 0, 0), (0, 0, 1), (3, -3, 1), (D, -D, 1), (D, -D, 1)]
    ns = run(drag)
    assert ns["_mouse_slot"] is None and ns["_mt_out"] == 1 and ns["continueRoutine"] is True
    # the edge of the box: inside just short of half the width / height, outside just beyond
    w, h = const("MOUSE_HIT_W"), const("MOUSE_HIT_H")
    assert run([(0, 0, 0), (D - w / 2 + 0.01, D + h / 2 - 0.01, 1)])["_mouse_slot"] == "UR"
    assert run([(0, 0, 0), (D - w / 2 - 0.01, D, 1)])["_mouse_slot"] is None
    # the four boxes do not overlap and none contains the centre
    for a in range(4):
        assert abs(POS[a][0]) > w / 2 and abs(POS[a][1]) > h / 2
