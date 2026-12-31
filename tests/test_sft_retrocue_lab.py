"""The lab program SFT_WM_retrocue_EN.py (a copy of SFT_WM_nochange_EN.py with a retro-cue before every probe of part 3).

The program cannot be run where these tests run (no PsychoPy), so, as in test_grt_nocue_lab.py, its SOURCE is checked:
constants and texts are read with ast, and the parts that differ from SFT_WM_nochange_EN.py are cut out of the file and
run with stand-ins:

  * the rules (pair_features, next_cue_type, cue_for, probe_form, cue_sound) and run_sets, for a whole session of
    6 blocks x 14 sets: the cue types per condition, which pair a cue shows, that a cue never mixes two pairs, the
    probe's own form for both values of PROBE_FORM, the columns of a row, the cue's noise file;
  * the PsychoPy routines (study, cue_interval, probe_trial) with a stand-in window, sound and clock: what is drawn for
    how long, in which order, and what is played.

What this cannot cover is PsychoPy itself: what the screen and the two noise kinds really look and sound like on the
lab machine, visual.Circle / ori=45 as drawn there, the sound's timing.
"""
import ast
import collections
import itertools
import os
import py_compile
import textwrap
import wave

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402
sys.path.insert(0, ROOT)
import sft_noise  # noqa: E402

FILE = os.path.join(ROOT, "SFT_WM_retrocue_EN.py")
SRC = open(FILE, encoding="utf-8").read()
OLD = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()
TREE = ast.parse(SRC)


def const(name, tree=TREE):
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return eval(compile(ast.Expression(n.value), FILE, "eval"), {"__builtins__": {}, "dict": dict})     # plain values and dict(...) of plain values
    raise AssertionError(name)


def block(start, end, src=SRC):
    """The source between two lines that each occur exactly once, dedented (start included, end excluded)."""
    assert src.count(start) == 1, start
    a = src.index(start)
    assert end in src[a:], end
    return textwrap.dedent(src[a:src.index(end, a + len(start))])


CUE_DUR, CUE_MIX, SHAPES = const("CUE_DUR"), const("CUE_MIX"), const("SHAPES")
N_BLOCKS, SETS_PER_BLOCK, PROBES_PER_SET = const("N_BLOCKS"), const("SETS_PER_BLOCK"), const("PROBES_PER_SET")
KINDS = sft_noise.sa.NOISE_KINDS
RULES = block("def snd_path(wav, *tag, kind=\"steady\"):", "def write_csv(path, rows):")
MAIN = block("COND = {", "calib_rows = []")
NEW_COLS = ["procedure", "cue_type", "cue_pair", "cue_shape", "cue_kind", "cue_dur", "snd_seed_cue", "probed_pair", "probe_form", "probe_shape", "probe_kind",
            "shape1", "shape2", "kind1", "kind2"]


class Mixer:
    """Stand-in for sft_noise.NoiseMixer: records what it is asked to mix, writes nothing but the cue files (cue_sound writes those itself)."""
    def __init__(self, outdir):
        self.outdir, self.calls = str(outdir), []

    def render(self, wav, seed, kind="steady"):
        self.calls.append((wav, seed, kind))
        return f"{wav}|{seed}|{kind}"


def session(tmp, form="as_studied", seed=3, blocks=None, sets=None):
    """run_sets of the program for a whole main task, with stand-ins for the screen and the participant.
    Returns the rows, what the stand-ins were called with, and the namespace."""
    seen = dict(study=[], probe=[], feedback=[])
    ns = dict(np=np, os=os, sft_noise=sft_noise, rng=np.random.default_rng(seed), MIX=Mixer(tmp), ROBOT=False, SUBJ="T", SND_SNR_DB=const("SND_SNR_DB"),
              SHAPES=SHAPES, NOISE_KINDS=KINDS, CUE_MIX=CUE_MIX, CUE_DUR=CUE_DUR, CUE_NOISE_SR=const("CUE_NOISE_SR"), PROBE_FORM=form, PROCEDURE=const("PROCEDURE"),
              write_csv=lambda path, rows: seen.setdefault("csv", set()).add(path), record=lambda row: None,
              feedback=lambda text: seen["feedback"].append(text),
              study=lambda c1, c2, s1, s2, shape1="square", shape2="square": seen["study"].append((c1, c2, s1, s2, shape1, shape2)),
              probe_trial=lambda col, snd, cue=None, shape="square": (seen["probe"].append((col, snd, dict(cue), shape)), ("n", 0.7))[1],
              make_study_set=lambda calib: {f"{a}{k}_{lv}{'_file' if a == 'audio' else ''}": f"{a}{k}{lv}" for a in ("color", "audio") for k in (1, 2) for lv in ("target", "H", "L")})
    exec(RULES, ns)
    exec(MAIN, ns)
    rows = []
    for b in range(1, (blocks or N_BLOCKS) + 1):
        ns["run_sets"](sets or SETS_PER_BLOCK, b, None, rows, with_feedback=False)
    return rows, seen, ns


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return session(tmp_path_factory.mktemp("cue"))


def test_the_file_compiles_and_the_defaults_are_the_ones_named():
    py_compile.compile(FILE, doraise=True)
    assert (CUE_DUR, CUE_MIX, const("PROBE_FORM")) == (1.0, dict(valid=2, invalid=1, none=1), "as_studied")
    assert SHAPES == ("square", "circle") and KINDS == ("steady", "pulsing") and const("PROCEDURE") == "retro_cue"
    # the counts, the limits and the SNR are those of the program it was copied from
    old = ast.parse(OLD)
    for name in ("N_PER_LEVEL", "N_WARMUP", "N_FILLER", "P_MATCH", "N_BLOCKS", "SETS_PER_BLOCK", "PROBES_PER_SET", "N_PRACTICE_SETS", "RESP_WINDOW", "SND_SNR_DB"):
        assert const(name) == const(name, old), name


def test_a_session_has_the_planned_number_of_each_cue_type_in_every_condition(run):
    rows = run[0]
    assert len(rows) == N_BLOCKS * SETS_PER_BLOCK * PROBES_PER_SET == 1344
    got = collections.Counter((r["cond_name"], r["cue_type"]) for r in rows)
    per = dict(AA=(168, 84, 84), **{k: (84, 42, 42) for k in ("HA", "LA", "AH", "AL")}, **{k: (42, 21, 21) for k in ("HH", "LH", "HL", "LL")})
    assert {k: tuple(got[(k, t)] for t in ("valid", "invalid", "none")) for k in per} == per
    # dealt from one deck per condition: every 4 successive probes of one condition hold exactly the mix
    for name in per:
        seq = [r["cue_type"] for r in rows if r["cond_name"] == name]
        assert all(collections.Counter(seq[i:i + 4]) == CUE_MIX for i in range(0, len(seq), 4)), name


def test_the_cue_shows_the_probed_pair_when_valid_the_other_pair_when_invalid_and_never_a_mix(run):
    rows = run[0]
    for r in rows:
        assert r["probed_pair"] == 1 + r["condition"] % 2
        assert r["targetCol"].startswith(f"color{r['probed_pair']}") and r["targetAud"].startswith(f"audio{r['probed_pair']}")    # COND: even = pair 1, odd = pair 2
        if r["cue_type"] == "none":
            assert (r["cue_pair"], r["cue_shape"], r["cue_kind"], r["snd_seed_cue"]) == ("", "", "", "")
            continue
        assert r["cue_pair"] == (r["probed_pair"] if r["cue_type"] == "valid" else 3 - r["probed_pair"])
        k = r["cue_pair"]
        assert (r["cue_shape"], r["cue_kind"]) == (r[f"shape{k}"], r[f"kind{k}"])               # both from ONE pair
        other = 3 - k
        assert r["cue_shape"] != r[f"shape{other}"] and r["cue_kind"] != r[f"kind{other}"]
    assert {(r["cue_type"], r["probed_pair"], r["cue_pair"]) for r in rows if r["cue_type"] != "none"} == {("valid", 1, 1), ("valid", 2, 2), ("invalid", 1, 2), ("invalid", 2, 1)}


def test_each_set_gives_one_pair_each_shape_and_each_noise_kind_independently(run):
    rows = run[0]
    sets = {(r["block"], r["set"]): (r["shape1"], r["shape2"], r["kind1"], r["kind2"]) for r in rows}
    assert len(sets) == 84
    for key in sets:                                                    # the same four values on all 16 rows of a set
        assert len({(r["shape1"], r["shape2"], r["kind1"], r["kind2"]) for r in rows if (r["block"], r["set"]) == key}) == 1
    assert all(sorted(v[:2]) == sorted(SHAPES) and sorted(v[2:]) == sorted(KINDS) for v in sets.values())
    assert set(sets.values()) == {(a, b, c, d) for (a, b) in itertools.permutations(SHAPES) for (c, d) in itertools.permutations(KINDS)}   # all four combinations occur
    # two independent fair draws: over many sets each of the four combinations comes up about a quarter of the time
    ns = run[2]
    ns["rng"] = np.random.default_rng(11)
    draws = collections.Counter((f["shape1"], f["kind1"]) for f in (ns["pair_features"]() for _ in range(4000)))
    assert len(draws) == 4 and all(abs(n / 4000 - 0.25) < 0.03 for n in draws.values())


def test_the_study_phase_draws_each_colour_in_its_pairs_shape_and_mixes_each_sound_with_its_pairs_noise(run):
    rows, seen, ns = run
    first = {(r["block"], r["set"]): r for r in reversed(rows)}
    studies = seen["study"]
    assert len(studies) == 84
    for st, r in zip(studies, [first[k] for k in sorted(first)]):
        c1, c2, s1, s2, shape1, shape2 = st
        assert (c1, c2, shape1, shape2) == ("color1target", "color2target", r["shape1"], r["shape2"])
        assert s1 == f"audio1target|{r['snd_seed_s1']}|{r['kind1']}" and s2 == f"audio2target|{r['snd_seed_s2']}|{r['kind2']}"
        assert r["snd_seed_s1"] == sft_noise.seed_for("study", r["block"], r["set"], "s1")      # the seed rule of SFT_WM_nochange_EN.py, whatever the kind


@pytest.mark.parametrize("form", ["as_studied", "neutral"])
def test_probe_form_switch(tmp_path, form):
    rows, seen, ns = session(tmp_path, form=form, blocks=1, sets=6)
    assert len(rows) == 96 == len(seen["probe"])
    for r, (col, snd, cue, shape) in zip(rows, seen["probe"]):
        want = (r[f"shape{r['probed_pair']}"], r[f"kind{r['probed_pair']}"]) if form == "as_studied" else ("diamond", "steady")
        assert (r["probe_form"], r["probe_shape"], r["probe_kind"]) == (form,) + want
        assert shape == want[0] and col == r["targetCol"]
        assert snd == f"{r['targetAud']}|{r['snd_seed_probe']}|{want[1]}"                      # the probe's sound is mixed with that kind
        assert r["snd_seed_probe"] == sft_noise.seed_for("probe", r["block"], r["set"], r["probe"])
        # the cue does not depend on the probe's form
        assert cue["type"] == r["cue_type"] and cue["shape"] == r["cue_shape"]
        assert (cue["sound"] is None) == (r["cue_type"] == "none")
    if form == "neutral":
        assert {r["probe_shape"] for r in rows} == {"diamond"} and {r["probe_kind"] for r in rows} == {"steady"}
    else:
        assert {r["probe_shape"] for r in rows} == set(SHAPES) and {r["probe_kind"] for r in rows} == set(KINDS)


def test_a_row_keeps_every_column_of_the_original_and_adds_the_cue_columns(run):
    rows, seen, _ = run
    r = rows[0]
    old_row = ["participant", "block", "set", "probe", "condition", "cond_name", "targetCol", "targetAud", "correct", "col_level", "snd_level",
               "ResponseBox.keys", "ResponseBox.rt", "snd_seed_probe"]                        # SFT_WM_nochange_EN.py: the row built in run_sets
    old_set = ["color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L", "audio1_target_file", "audio1_H_file", "audio1_L_file",
               "audio2_target_file", "audio2_H_file", "audio2_L_file", "snd_seed_s1", "snd_seed_s2", "snd_snr_db"]
    assert all(k in r for k in old_row + old_set + NEW_COLS)
    assert list(r)[:len(old_row)] == old_row
    assert {x["procedure"] for x in rows} == {"retro_cue"} and {x["cue_dur"] for x in rows} == {CUE_DUR}
    assert seen["csv"] == {"data/T_retrocue_main.csv"}
    # no output of this program can be taken for the original's: "simple" is in no file name it writes
    body = SRC.split('"""', 2)[2]                                                   # the program after its docstring
    assert "_simple_" not in body and "{SUBJ}_SFT_WM_{" not in body
    assert all(n in body for n in ("{SUBJ}_retrocue_calib_trials.csv", "{SUBJ}_retrocue_calib.json", "{SUBJ}_retrocue_main.csv", "{SUBJ}_SFT_WM_retrocue_{"))


def test_the_cue_noise_is_noise_alone_of_the_cued_kind_with_its_own_seed(run):
    rows, _, ns = run
    cued = [r for r in rows if r["cue_type"] != "none"]
    assert len(cued) == 1008 and len({r["snd_seed_cue"] for r in cued}) == 1008
    assert all(r["snd_seed_cue"] == sft_noise.seed_for("cue", r["block"], r["set"], r["probe"]) for r in cued)
    assert all(len({r["snd_seed_cue"], r["snd_seed_probe"], r["snd_seed_s1"], r["snd_seed_s2"]}) == 4 for r in cued)   # never the noise sample of a studied sound or of the probe
    files = sorted(os.listdir(ns["MIX"].outdir))
    assert len(files) == 1008 and all(f.startswith("cue_") for f in files)
    for r in cued[:6]:
        path = os.path.join(ns["MIX"].outdir, f"cue_{r['cue_kind']}_{r['snd_seed_cue']}.wav")
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            y = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float) / 32768
        assert sr == const("CUE_NOISE_SR") and abs(n / sr - CUE_DUR) < 1e-3
        sr2, want = sft_noise.noise_alone(r["cue_kind"], CUE_DUR, r["snd_seed_cue"], sr=sr)
        assert np.max(np.abs(y - want)) < 1e-3                                          # the file is sft_noise.noise_alone, written at 16 bits
        assert abs(np.sqrt(np.mean(y ** 2)) - sft_noise.sa.OUTPUT_RMS) < 0.01           # same level for both kinds: loudness is not what tells them apart


def test_the_decks_are_reset_between_practice_and_main_and_the_texts_explain_the_cue():
    tail = SRC[SRC.index("main_rows = []"):]
    assert tail.index("run_sets(N_PRACTICE_SETS, 0") < tail.index("CUE_DECKS.clear()") < tail.index("for b in range(1, N_BLOCKS + 1):")
    text = const("MAIN_TEXT")
    for words in ("grey shape", "short noise", "usually, but not always", "Sometimes there is no grey shape", "press Y", "press N", "square", "circle", "steady", "pulsing"):
        assert words in text, words
    assert set(const("PROBE_FORM_TEXT")) == {"as_studied", "neutral"} and "{probe_form}" in text
    assert "show(MAIN_TEXT.format(probe_form=PROBE_FORM_TEXT[PROBE_FORM]))" in tail


def test_the_calibration_is_the_originals():
    """Parts 1 and 2 are not changed: the same code as SFT_WM_nochange_EN.py apart from the output file's name, so no cue,
    squares (study and probe_trial are called without a shape) and steady noise (snd_path without a kind)."""
    cut = lambda src: src[src.index("def write_csv(path, rows):"):src.index("def make_study_set(calib):")]      # noqa: E731
    assert cut(SRC).replace("_retrocue_calib_trials", "_simple_calib_trials") == cut(OLD)
    one = lambda src: src[src.index("    def one_trial(c1, c2, s1, s2, probe_col, probe_snd):"):src.index("    def feedback(text):")]     # noqa: E731
    assert one(SRC) == one(OLD) and "study(c1, c2, s1, s2)" in one(SRC) and "probe_trial(probe_col, probe_snd)" in one(SRC)


# ---- the PsychoPy routines, run with stand-ins ----
class Screen:
    """Window, clock, keyboard and sound in one: every flip is one frame of 1/60 s; what was drawn in the frame and
    what is playing are written down."""
    def __init__(self):
        self.t, self.frames, self.drawn, self.playing, self.sounds = 0.0, [], [], None, []

    def flip(self):
        self.frames.append((round(self.t, 4), tuple(self.drawn), self.playing))
        self.drawn = []
        self.t += 1 / 60

    def stim(self, name):
        scr = self

        class S:
            fillColor = None

            def draw(self):
                scr.drawn.append((name, self.fillColor))
        return S()

    # core / clock
    def getTime(self):
        return self.t

    def reset(self):
        self.t0 = self.t

    # keyboard
    def getKeys(self, *a, **k):
        return []

    def clearEvents(self):
        pass

    # sound
    def setSound(self, f, secs=1, hamming=True):
        self.sounds.append((round(self.t, 4), f, secs))
        self._next = f

    def play(self):
        self.playing = self._next

    def stop(self):
        self.playing = None


def routines():
    scr = Screen()
    clock = type("Clock", (), dict(getTime=lambda self: scr.t - scr.t0, reset=lambda self: scr.reset()))()
    ns = dict(win=scr, core=scr, kb=scr, snd=scr, clock=clock, fix=scr.stim("fix"), CUE_DUR=CUE_DUR, RESP_WINDOW=const("RESP_WINDOW"),
              STIM_L={s: scr.stim(f"left_{s}") for s in SHAPES}, STIM_R={s: scr.stim(f"right_{s}") for s in SHAPES},
              STIM_C={s: scr.stim(f"probe_{s}") for s in SHAPES + ("diamond",)}, CUE_STIM={s: scr.stim(f"cue_{s}") for s in SHAPES})
    exec(block("    def present(draw, secs, play=None, play_secs=1):", "    def one_trial(c1, c2, s1, s2, probe_col, probe_snd):"), ns)
    return scr, ns


def spans(frames):
    """[(what was drawn, sound playing, number of frames)] for successive runs of identical frames."""
    out = []
    for _, drawn, playing in frames:
        key = (drawn, playing)
        if out and out[-1][0] == key:
            out[-1][1] += 1
        else:
            out.append([key, 1])
    return [(k[0], k[1], n) for k, n in out]


def test_study_draws_the_two_shapes_given():
    scr, ns = routines()
    ns["study"]("#111111", "#222222", "s1.wav", "s2.wav", "circle", "square")
    got = spans(scr.frames)
    assert [(d, p) for d, p, n in got] == [((("fix", None),), None), ((("left_circle", "#111111"),), None), ((("right_square", "#222222"),), None), ((), "s1.wav"), ((), "s2.wav")]
    assert [round(n / 60, 1) for _, _, n in got] == [0.3, 1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("cue_type", ["valid", "none"])
def test_probe_trial_fixation_then_cue_interval_then_probe(cue_type):
    scr, ns = routines()
    cue = dict(type=cue_type, shape="" if cue_type == "none" else "circle", sound=None if cue_type == "none" else "cue.wav")
    key, rt = ns["probe_trial"]("#333333", "probe.wav", cue=cue, shape="diamond")
    assert (key, rt) == (None, None)                                       # nobody answers: the trial runs to the end of the window
    got = spans(scr.frames)
    if cue_type == "none":      # the cross stays for the fixation and the cue interval: one run of 1.3 s, nothing played
        assert got[0][:2] == ((("fix", None),), None) and round(got[0][2] / 60, 2) == round(0.3 + CUE_DUR, 2)
        rest = got[1:]
        assert [s[1] for s in scr.sounds] == ["probe.wav"]
    else:                       # the grey shape and the noise alone, both for the whole interval
        assert got[0] == ((("fix", None),), None, 18)
        assert got[1][:2] == ((("cue_circle", None),), "cue.wav") and round(got[1][2] / 60, 2) == CUE_DUR
        rest = got[2:]
        assert [(s[1], s[2]) for s in scr.sounds] == [("cue.wav", CUE_DUR), ("probe.wav", 1)]
    assert rest[0][:2] == ((("probe_diamond", "#333333"),), "probe.wav") and round(rest[0][2] / 60, 1) == 1.0
    assert rest[1][:2] == ((), None) and abs((rest[0][2] + rest[1][2]) / 60 - const("RESP_WINDOW")) < 0.05      # then a blank screen up to the response window
    assert len(rest) == 2


def test_without_a_cue_argument_the_probe_trial_is_the_originals():
    """The calibration calls probe_trial(probe_col, probe_snd): no cue interval, a square."""
    scr, ns = routines()
    ns["probe_trial"]("#444444", "p.wav")
    got = spans(scr.frames)
    assert got[0] == ((("fix", None),), None, 18) and got[1][:2] == ((("probe_square", "#444444"),), "p.wav")
    assert [s[1] for s in scr.sounds] == ["p.wav"]
