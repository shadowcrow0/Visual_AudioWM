"""The retro-cue lab program GRTv3_retrocue_EN.py (a copy of GRTv3_nocue_EN.py with a cue between mask and probe; DECISIONS 55).

The program cannot be run where these tests run (no PsychoPy), so, as in test_grt_nocue_lab.py, its SOURCE is checked:
constants and texts are read with ast, and the blocks that differ from GRTv3_nocue_EN.py (the plan with three kinds of
trial, the shape and noise of the items, the ShapeSet stand-in for a Builder component, the preparation of cue and
probe, the cue interval, the scoring of an intrusion) are cut out of the file and run with stand-ins for the window,
the mouse, the clocks, the sounds and the experiment handler. Not covered: PsychoPy itself (what the screen looks
like, the timing of the cue's noise, getPos / getPressed on the lab machine).
"""
import ast
import builtins
import collections
import os
import py_compile
import sys
import textwrap

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mouse_measures import HoldTracker  # noqa: E402

FILE = os.path.join(ROOT, "GRTv3_retrocue_EN.py")
SRC = open(FILE, encoding="utf-8").read()
NOCUE = open(os.path.join(ROOT, "GRTv3_nocue_EN.py"), encoding="utf-8").read()
TREE = ast.parse(SRC)
D = 10.0 / 2 ** 0.5
POS = [(D, D), (-D, D), (-D, -D), (D, -D)]
NAMES = ["UR", "UL", "BL", "BR"]
SHAPES, KINDS = ["square", "circle"], ["steady", "pulsing"]


def const(name, tree=TREE):
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(n.value)
            if isinstance(t, ast.Tuple) and name in [getattr(e, "id", None) for e in t.elts]:
                return ast.literal_eval(n.value)[[e.id for e in t.elts].index(name)]
    raise AssertionError(name)


def block(start, end):
    """The source between two lines that each occur exactly once, dedented (start included, end excluded)."""
    assert SRC.count(start) == 1, start
    a = SRC.index(start)
    assert end in SRC[a:], end
    return textwrap.dedent(SRC[a:SRC.index(end, a + len(start))])


def _names(tree):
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


R = const("MOUSE_START_RADIUS")
CUE_DUR, CUE_GAP = const("CUE_DUR"), const("CUE_GAP")
INSTR = [ast.literal_eval(k.value) for n in ast.walk(TREE) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "instruction_normal_text"
         for k in n.value.keywords if k.arg == "text"][0]


# ---- (a) the file ----
def test_the_file_compiles_and_is_a_program_of_its_own(tmp_path):
    py_compile.compile(FILE, cfile=str(tmp_path / "x.pyc"), doraise=True)
    assert const("expName") == "GRTv3_retrocue" and const("expName", ast.parse(NOCUE)) == "GRTv3_nocue"
    # a name that is read but bound nowhere would be a NameError on the lab machine: none beyond those of the program copied
    read, bound = _names(TREE)
    old_read, old_bound = _names(ast.parse(NOCUE))
    assert (read - bound) <= (old_read - old_bound), sorted((read - bound) - (old_read - old_bound))
    assert "thisExp.addData('procedure',     'retro_cue')" in SRC and "'no_cue'" not in SRC


def test_constants_and_texts():
    assert const("CUE_MIX") == {"valid": 2, "invalid": 1, "none": 1} and (CUE_DUR, CUE_GAP) == (1.0, 0.0)
    assert const("SHAPES") == SHAPES and const("NOISE_KINDS") == KINDS
    import snr_audio
    assert tuple(const("NOISE_KINDS")) == snr_audio.NOISE_KINDS
    assert const("PROBE_FORM") in ("as_studied", "neutral") and const("PREMAIN_PROBE_FORM") == "neutral"
    assert (const("N_ADAPT_COL"), const("N_ADAPT_SND"), const("N_PRACTICE"), const("N_PER_CELL"), const("BLOCK_SIZE")) == (72, 72, 15, 36, 144)
    assert const("STUDY_CIRCLE_RADIUS") * 2 == 4.0 and const("CUE_GREY") != [0, 0, 0]          # as wide as a square; not the background
    keys, mouse = const("KEYS_INSTRUCTION"), const("MOUSE_INSTRUCTION")
    assert INSTR.count(keys) == 1
    for text in (INSTR, INSTR.replace(keys, mouse)):
        for said in ("Each one is a square or a circle", "either steady or pulsing", "a grey shape together with a short noise",
                     "It points to the item that had this shape and this kind of noise", "but not always", "on some trials there is no hint",
                     "an empty frame appears in each corner", "not during calibration"):
            assert said in text, said
    assert "From now on a hint (a grey shape " in SRC and "all the shapes have the same colour" in SRC and "coloured squares" not in SRC


# ---- (b) the plan, run from the source ----
def run_plan(seed=1):
    class Text:
        text = INSTR

    ns = dict(np=np, rng=np.random.default_rng(seed), instruction_normal_text=Text())
    exec(compile(block("    CUE_MIX     = {'valid': 2", "    practice_correct = 0\n"), "GRTv3_retrocue_EN.py plan", "exec"), ns)
    return ns


def test_the_plan_has_three_kinds_of_trial_in_every_cell_and_every_block():
    ns = run_plan()
    assert (ns["N_MP"], ns["N_MAIN"], ns["N_TRIALS"], ns["n_blocks"], ns["N_PRE"]) == (6, 576, 72 + 72 + 15 + 576, 4, 159)
    assert ns["PER_CELL"] == {"valid": 18, "invalid": 9, "none": 9}
    main = ns["main_plan"]
    assert collections.Counter(t[0] for t in main) == {"valid": 288, "invalid": 144, "none": 144}
    cells = [(it, sp) for it in range(4) for sp in range(4)]
    assert collections.Counter((ty, it, sp) for ty, it, _, sp in main) == {(ty, it, sp): n for ty, n in ns["PER_CELL"].items() for it, sp in cells}
    # an invalid trial cues another item: each of the three others equally often in every cell
    assert collections.Counter((it, rel, sp) for ty, it, rel, sp in main if ty == "invalid") == {(it, rel, sp): 3 for it, sp in cells for rel in (1, 2, 3)}
    assert all(rel == 0 for ty, _, rel, _ in main if ty != "invalid")
    for b in range(4):
        part = main[b * 144:(b + 1) * 144]
        assert collections.Counter(t[0] for t in part) == {"valid": 72, "invalid": 36, "none": 36}
        assert collections.Counter((it, sp) for _, it, _, sp in part) == {c: 9 for c in cells}
        per = collections.Counter((ty, it, sp) for ty, it, _, sp in part)                  # 18 / 9 / 9 over 4 blocks: 4 or 5, 2 or 3, 2 or 3
        assert all(per[("valid", it, sp)] in (4, 5) and per[("invalid", it, sp)] in (2, 3) and per[("none", it, sp)] in (2, 3) for it, sp in cells)
    # calibration and mouse practice: no cue; the item is decided on the trial
    pre = ns["adapt_plan"] + ns["mouse_practice_plan"]
    assert len(pre) == 150 and all(ty == "none" and it is None and rel == 0 for ty, it, rel, _ in pre)
    # practice: the three kinds, 15 different cells
    practice = ns["practice_plan"]
    assert collections.Counter(t[0] for t in practice) == {"valid": 7, "invalid": 4, "none": 4}
    assert len({(it, sp) for _, it, _, sp in practice}) == 15
    assert all((rel in (1, 2, 3)) == (ty == "invalid") for ty, _, rel, _ in practice)
    assert run_plan(2)["main_plan"] != main


# ---- (c) shape and noise of the four items ----
def test_the_four_items_carry_the_four_shape_x_noise_combinations_independently_of_colour_and_syllable():
    code = compile(block("        item_feat  = [int(_x) for _x in rng.permutation(4)]\n", "        itemAudi   = snd.make_many("), "features", "exec")
    rng = np.random.default_rng(3)
    seen = collections.Counter()
    for _ in range(4000):
        ns = dict(rng=rng, SHAPES=SHAPES, NOISE_KINDS=KINDS)
        exec(code, ns)
        combos = list(zip(ns["item_shape"], ns["item_kind"]))
        assert len(set(combos)) == 4                                   # the cue (one shape + one noise) fits exactly one item
        for item, c in enumerate(combos):
            seen[(item, c)] += 1
    assert len(seen) == 16 and all(abs(v - 1000) < 120 for v in seen.values())       # every item gets every combination equally often
    assert "tags=[f'item{_i}' for _i in range(4)], kinds=item_kind)" in SRC
    assert "            _st.setShape(item_shape[quad_content[_q]])" in SRC


class Shape:
    def __init__(self, name, log):
        self.name, self.log, self.fill, self.pos, self.auto = name, log, None, None, False

    def setFillColor(self, c):
        self.fill = c

    def setPos(self, p):
        self.pos = tuple(p)

    def setAutoDraw(self, on):
        self.auto = bool(on)

    def draw(self):
        self.log.append(self.name)


def shape_set():
    ns = {}
    exec(compile(block("    class ShapeSet:\n", "    STUDY_CIRCLE_RADIUS = 2.0"), "ShapeSet", "exec"), ns)
    return ns["ShapeSet"]


def test_a_shape_set_draws_one_shape_and_keeps_the_builders_bookkeeping():
    ShapeSet, log = shape_set(), []
    sq, ci, di = Shape("sq", log), Shape("ci", log), Shape("di", log)
    s = ShapeSet("targetC", {"square": sq, "circle": ci, "diamond": di})
    assert s.name == "targetC" and s.status is None and s.shape == "square"
    s.setFillColor("#aabbcc"); s.setPos((1, 2))
    assert [x.fill for x in (sq, ci, di)] == ["#aabbcc"] * 3 and [x.pos for x in (sq, ci, di)] == [(1, 2)] * 3
    s.setAutoDraw(True)
    assert (sq.auto, ci.auto, di.auto) == (True, False, False)
    s.setShape("circle")                                               # a new trial: the old shape is taken off the screen first
    assert (sq.auto, ci.auto, di.auto) == (False, False, False)
    s.setAutoDraw(True); s.draw()
    assert (sq.auto, ci.auto, di.auto) == (False, True, False) and log == ["ci"]
    s.setAutoDraw(False)
    assert not (sq.auto or ci.auto or di.auto)
    s.status, s.tStart, s.tStartRefresh = 1, 0.5, 0.6                  # what the Builder code writes on a component
    with pytest.raises(ValueError):
        s.setShape("star")
    # the four study positions and the probe are such sets; the cue has its own two shapes
    for line in ("    colorUR = ShapeSet('colorUR', {'square': colorUR, 'circle': _circle('colorUR_circle')})",
                 "    targetC = ShapeSet('targetC', {'square': targetC, 'circle': _circle('targetC_circle'), 'diamond': targetC_diamond})",
                 "    cue_shapes = {'square': cue_square, 'circle': _circle('cue_circle', 'rgb', CUE_GREY)}"):
        assert line in SRC, line


# ---- (d) what the cue and the probe are on a trial ----
class Snd:
    def __init__(self):
        self.made = []

    def make(self, db, tag=None, kind="steady"):
        self.made.append((tag, db, kind))
        return f"{tag}_{db}_{kind}.wav"

    def make_cue(self, kind, dur, tag="cue"):
        self.made.append((tag, kind, dur))
        return f"cue_{kind}.wav"


class Player:
    def __init__(self, name, log):
        self.name, self.log, self.sound = name, log, None

    def setSound(self, path, secs=None, hamming=True):
        self.sound = (path, secs)

    def setVolume(self, v, log=False):
        pass

    def seek(self, t):
        pass

    def play(self, when=None):
        self.log.append(("play", self.name))

    def stop(self):
        self.log.append(("stop", self.name))


def prepare(cue_type, target_item, relation, phase="main", probe_form="as_studied", feat=(0, 1, 2, 3), quad=(2, 0, 3, 1)):
    ShapeSet, log = shape_set(), []
    ns = dict(cue_type=cue_type, target_item=target_item, relation=relation, phase=phase, quad_content=list(quad), POS=POS,
              target_quad=list(quad).index(target_item), itemColhex=["#111111", "#222222", "#111111", "#222222"], snd=Snd(),
              SNR_LEVELS=[6.0, -6.0], ITEM_SNR=[0, 0, 1, 1], item_shape=[SHAPES[f & 1] for f in feat], item_kind=[KINDS[f >> 1] for f in feat],
              PROBE_FORM=probe_form, PREMAIN_PROBE_FORM=const("PREMAIN_PROBE_FORM"), CUE_DUR=CUE_DUR, cueAudi=Player("cueAudi", log),
              targetAudi=Player("targetAudi", log), log=log,
              targetC=ShapeSet("targetC", {k: Shape(k, log) for k in ("square", "circle", "diamond")}))
    exec(compile(block("        cued_item = None if cue_type == 'none'", "        # the start circle: shown alone when the mask has ended"), "prepare", "exec"), ns)
    return ns


def test_the_cue_fits_the_probed_item_another_item_or_nothing():
    feat = (2, 1, 0, 3)                                                # item 0 square+pulsing, 1 circle+steady, 2 square+steady, 3 circle+pulsing
    shape = [SHAPES[f & 1] for f in feat]
    kind = [KINDS[f >> 1] for f in feat]
    for target in range(4):
        v = prepare("valid", target, 0, feat=feat)
        assert v["cued_item"] == target and (v["cue_shape"], v["cue_kind"]) == (shape[target], kind[target])
        assert v["cue_noise"] == f"cue_{kind[target]}.wav" and v["cueAudi"].sound == (v["cue_noise"], CUE_DUR)
        assert v["POS_cue"] == POS[v["quad_content"].index(target)] == POS[v["target_quad"]]
        for rel in (1, 2, 3):
            i = prepare("invalid", target, rel, feat=feat)
            cued = target ^ rel
            assert i["cued_item"] == cued != target and (i["cue_shape"], i["cue_kind"]) == (shape[cued], kind[cued])
            assert (i["cue_shape"], i["cue_kind"]) != (shape[target], kind[target])       # never the probed item's combination
            assert i["POS_cue"] == POS[i["quad_content"].index(cued)] and i["cue_idx"] != i["target_quad"]
        n = prepare("none", target, 0, feat=feat)
        assert n["cued_item"] is None and n["cue_idx"] is None and (n["cue_shape"], n["cue_kind"], n["cue_noise"], n["POS_cue"]) == ("", "", "", "")
        assert n["cueAudi"].sound is None and [m for m in n["snd"].made if m[0] == "cue"] == []
        # the probe: colour and SNR of the probed item under every cue
        for ns in (v, n):
            assert ns["cue_color"] == ns["itemColhex"][target] and ns["snd"].made[0][:2] == ("probe", [6.0, 6.0, -6.0, -6.0][target])
            assert ns["targetAudi"].sound == (ns["cue_audi"], 1.0) and ns["PROBE_POS"] == (0.0, 0.0)


def test_the_probe_form_switch_and_the_neutral_probe_before_the_main_task():
    feat = (2, 1, 0, 3)
    for target in range(4):
        a = prepare("valid", target, 0, probe_form="as_studied", feat=feat)
        assert (a["probe_form"], a["probe_shape"], a["probe_kind"]) == ("as_studied", SHAPES[feat[target] & 1], KINDS[feat[target] >> 1])
        assert a["targetC"].shape == a["probe_shape"] and a["snd"].made[0][2] == a["probe_kind"]
        b = prepare("valid", target, 0, probe_form="neutral", feat=feat)
        assert (b["probe_form"], b["probe_shape"], b["probe_kind"]) == ("neutral", "diamond", "steady") and b["targetC"].shape == "diamond"
        assert b["snd"].made[0][2] == "steady" and (b["cue_shape"], b["cue_kind"]) == (a["cue_shape"], a["cue_kind"])     # the cue is not changed by it
        assert prepare("none", target, 0, phase="practice", probe_form="as_studied", feat=feat)["probe_form"] == "as_studied"
        for phase in ("practice_mouse", "adapt_col", "adapt_snd"):       # calibration: never a probe that shows the item's shape
            c = prepare("none", target, 0, phase=phase, probe_form="as_studied", feat=feat)
            assert (c["probe_form"], c["probe_shape"], c["probe_kind"]) == ("neutral", "diamond", "steady")


# ---- (e) the cue interval, run from the source ----
class World:
    """One simulated clock; win.flip() is the only thing that makes time pass (1/60 s)."""

    def __init__(self, mouse_at, cue_shape, hold_on=True):
        self.now, self.flips, self.log = 0.0, 0, []
        w = self

        class Clock:
            def __init__(self):
                self.t0 = w.now

            def getTime(self):
                return w.now - self.t0

        class Win:
            def flip(self):
                w.now += 1 / 60.0
                w.flips += 1

            def getFutureFlipTime(self, clock=None):
                return clock.getTime()

        class Mouse:
            def getPos(self):
                return mouse_at(w.now)[:2]

            def getPressed(self):
                return [mouse_at(w.now)[2], 0, 0]

        class Stim:
            def __init__(self, name):
                self.name = name

            def draw(self):
                w.log.append((round(w.now, 4), self.name))

        class Keys:
            def getKeys(self, keyList=None):
                return []

        class Exp:
            def timestampOnFlip(self, win, name):
                w.log.append((round(w.now, 4), "stamp:" + name))

        class Core:
            pass

        Core.Clock = Clock
        hold = HoldTracker(R)
        if hold_on:
            hold.update(0.0, 0.0, True, False, 0.0)                    # the gate before the cue let the trial through: held on the circle
        self.ns = dict(resp_mouse=Mouse(), win=Win(), core=Core, _hold_clock=Clock(), defaultKeyboard=Keys(), _hold_on=hold_on, _hold=hold,
                       cue_shapes={"square": Stim("cue_square"), "circle": Stim("cue_circle")}, cue_shape=cue_shape, Fixation=Stim("Fixation"),
                       cueAudi=Player("cueAudi", self.log), CUE_DUR=CUE_DUR, CUE_GAP=CUE_GAP, frameTolerance=0.001, thisExp=Exp(), endExperiment=None)


def run_cue(cue_shape, mouse_at=lambda now: (0.0, 0.0, 1), hold_on=True, gap=None):
    body = block("        _cue_stim  = cue_shapes.get(cue_shape)", '        # --- Ending Routine "ready" ---\n')
    code = "def cue():\n    global _mp, cue_dur_measured\n" + textwrap.indent(body, "    ")
    w = World(mouse_at, cue_shape, hold_on)
    if gap is not None:
        w.ns["CUE_GAP"] = gap
    exec(compile(code, "GRTv3_retrocue_EN.py cue interval", "exec"), w.ns)
    w.ns["cue"]()
    return w


def test_the_cue_is_on_for_cue_dur_with_its_noise_and_the_fixation_cross_stands_in_when_there_is_none():
    for shape in ("square", "circle"):
        w = run_cue(shape)
        drawn = [d for d in w.log if isinstance(d[0], float) and not str(d[1]).startswith("stamp")]
        assert {d[1] for d in drawn} == {"cue_" + shape} and len(drawn) == w.flips == 60          # every frame of 1 s at 60 Hz
        assert abs(w.ns["cue_dur_measured"] - CUE_DUR) < 0.02
        assert [x for x in w.log if x[0] in ("play", "stop")] == [("play", "cueAudi"), ("stop", "cueAudi")]
        assert w.log[0] == (0.0, "stamp:cue.started") and w.ns["_hold"].ok and w.ns["_hold"].broken == 0
    w = run_cue("")                                                    # a trial without a cue
    drawn = [d for d in w.log if isinstance(d[0], float) and not str(d[1]).startswith("stamp")]
    assert {d[1] for d in drawn} == {"Fixation"} and w.flips == 60 and not [x for x in w.log if x[0] in ("play", "stop")]
    # a gap after the cue: the same number of cue frames, then empty frames
    w = run_cue("circle", gap=0.5)
    assert w.flips == 90 and len([d for d in w.log if d[1] == "cue_circle"]) == 60 and abs(w.ns["cue_dur_measured"] - 1.5) < 0.02


def test_letting_go_during_the_cue_is_counted_and_the_trial_goes_on():
    w = run_cue("square", mouse_at=lambda now: (0.0, 0.0, 0 if 0.4 <= now < 0.6 else 1))
    assert w.flips == 60 and w.ns["_hold"].broken == 1 and not w.ns["_hold"].ok          # the response screen still comes; hold_ok will be 0
    w = run_cue("square", mouse_at=lambda now: (0.0 if now < 0.5 else 3.0, 0.0, 1))       # dragged off the circle before the frames appear
    assert w.ns["_hold"].broken == 1 and not w.ns["_hold"].ok
    w = run_cue("circle", hold_on=False)                               # the key answer: the cue is shown all the same
    assert w.flips == 60 and len([d for d in w.log if d[1] == "cue_circle"]) == 60


# ---- (f) scoring: the cued item chosen on an invalid trial is an intrusion ----
def answer(quad, target_item, cued_item, slot):
    class Keys:
        keys, rt = [], 0.9

    class Mouse:
        def setVisible(self, v):
            pass

    class Frame:
        def setPos(self, p):
            pass

    ns = dict(quad_content=list(quad), POS=POS, FRAMES=[Frame() for _ in NAMES], target_item=target_item, cued_item=cued_item,
              key_resp_2=Keys(), RESPONSE_MODE="mouse", resp_mouse=Mouse(), _mouse_slot=slot)
    exec(compile(block("        opt_perm = [int(x) for x in quad_content]\n", "        # create starting attributes for key_resp_2\n"), "prepare", "exec"), ns)
    exec(compile(block("        KEY_TO_SLOT = {'i': 'UL', 'o': 'UR', 'k': 'BL', 'l': 'BR'}\n", "        thisExp.addData('opt_perm',     str(opt_perm))\n"), "score", "exec"), ns)
    return ns


def test_scoring_by_cue_type():
    quad = [2, 0, 3, 1]                                                # studied at UR, UL, BL, BR
    out = {s: answer(quad, 3, 1, s)["outcome"] for s in NAMES}         # invalid: item 3 probed, item 1 cued
    assert out == {"UR": "other", "UL": "other", "BL": "correct", "BR": "intrusion"}
    assert answer(quad, 3, 1, "BR")["err_rel"] == 2                    # the cued item differs from the probed one in the syllable
    out = {s: answer(quad, 3, None, s)["outcome"] for s in NAMES}      # no cue: nothing can be an intrusion
    assert out == {"UR": "other", "UL": "other", "BL": "correct", "BR": "other"}
    out = {s: answer(quad, 3, 3, s)["outcome"] for s in NAMES}         # valid
    assert out == {"UR": "other", "UL": "other", "BL": "correct", "BR": "other"}


def test_the_data_row_has_the_cue_columns_and_keeps_those_of_the_no_cue_program():
    ready = block('        # --- Ending Routine "ready" ---\n', '        # --- Prepare to start Routine "task" ---\n')
    cols = [l.split("'")[1] for l in ready.split("\n") if l.startswith("thisExp.addData(")]
    a = NOCUE.index('        # --- Ending Routine "ready" ---\n')
    old = [l.split("'")[1] for l in textwrap.dedent(NOCUE[a:NOCUE.index('        # --- Prepare to start Routine "task" ---\n', a)]).split("\n") if l.startswith("thisExp.addData(")]
    assert set(old) <= set(cols)
    assert [c for c in cols if c not in old] == ["cue_type", "item_shape", "item_kind", "cue_shape", "cue_kind", "cue_noise", "cue_dur", "cue_gap",
                                                 "cue_dur_measured", "probe_form", "probe_shape", "probe_kind"]
    for line in ("thisExp.addData('cued_item',     '' if cued_item is None else int(cued_item))",
                 "thisExp.addData('cue_valid',     cue_valid)", "cue_valid = {'valid': 1, 'invalid': 0}.get(cue_type, '')"):
        assert line in SRC, line
