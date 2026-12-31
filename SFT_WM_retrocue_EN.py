#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SFT_WM_retrocue_EN.py: the SFT experiment with a RETRO-CUE before every probe of the main task (2026-12-31). A copy of
SFT_WM_nochange_EN.py; that program is not changed and stays the one without a cue. What is the same: the two
calibrations (parts 1 and 2: no cue, squares, steady noise), the fit, the levels and targets (adaptive_vawm_EN.py),
the sets, the 16 probes of a set, the y / n answer, the response window, the counts.

What differs, in part 3 only (search for "retro-cue" below):
  * A set has two PAIRS: pair 1 = colour 1 + sound 1, pair 2 = colour 2 + sound 2 (every probe already tested one of
    them: COND). Per set, at random, one pair's colour is drawn as a square and the other's as a circle; one pair's
    sound is mixed with steady noise and the other's with pulsing noise (same spectrum, same SNR; sft_noise kind=).
    Shape and noise kind are drawn independently of each other.
  * Every probe: fixation 0.3 s -> cue interval CUE_DUR -> probe -> y / n as before (RT from the probe's onset).
        valid    a grey shape on the centre + noise alone (no syllable): the shape and the noise kind of the PROBED pair
        invalid  the shape and the noise kind of the OTHER pair
        none     the fixation cross stays for CUE_DUR, no sound
    A cue never shows the shape of one pair with the noise kind of the other.
  * Cue types are dealt valid : invalid : none = CUE_MIX from one shuffled deck per condition name (AA, HA, ...), so
    that every 4 probes of one condition hold 2 valid, 1 invalid, 1 none.
  * PROBE_FORM says how the probe itself is drawn and mixed (as studied, or in a neutral form).
Not decided by the researcher, built on defaults (each marked DEFAULT at its constant): CUE_DUR, CUE_MIX, PROBE_FORM,
CUE_COLOUR, the circle's size, what fills the cue interval of a no-cue probe, the wording of the instructions.
Known gap: the levels are calibrated with squares and steady noise only; pulsing noise is first heard in part 3.

    Run directly from Coder.                     real session
    python SFT_WM_retrocue_EN.py --robot             robot answers by itself, no window (tests the flow)
    python SFT_WM_retrocue_EN.py --robot --quick     robot + shortened fit + one block (finishes in minutes)

Outputs (all in data/; "retrocue" in every name, so that nothing written for SFT_WM_nochange_EN.py reads them by accident):
    <subj>_retrocue_calib_trials.csv   every calibration trial (plain csv)
    <subj>_retrocue_calib.json         the calibrated H / L
    <subj>_retrocue_main.csv           one row per probe of the main task: the columns of <subj>_simple_main.csv plus the cue columns
    <subj>_SFT_WM_retrocue_<date>.csv / .psydat / .log   PsychoPy standard format (all calibration + practice + main trials)
"""
import csv
import json
import os
import sys
import time

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
os.chdir(os.path.dirname(os.path.abspath(__file__)))

ROBOT = "--robot" in sys.argv
QUICK = "--quick" in sys.argv

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
# LEVELS_COLOUR / LEVELS_AUDIO / CALIB_LINK / CALIB_BIAS / CALIB_PLATEAU live in adaptive_vawm_EN.py (one source of truth; imported below)
N_PER_LEVEL = 5
P_MATCH = 1 / 4
N_WARMUP = 10
N_FILLER = 8
FIT_KW = dict(tune=1000, draws=1000, chains=4, nuts_sampler="nutpie", target_accept=0.95)   # 0.95: the ogival + b0 fit showed 10-24 divergences at the 0.9 default on EN01 s002 (DECISIONS 25)
RT_MIN, RT_MAX = 0.15, 3.0
N_BLOCKS = 6
SETS_PER_BLOCK = 14
PROBES_PER_SET = 16          # per set: AA x4, single distractor x2 each, double distractor x1 each (Houpt et al. 2014 Table 3, target collapsed to one level)
N_PRACTICE_SETS = 2
RESP_WINDOW = 3.0
OTHER_TARGETS_CHANGE = False
PROV_DE_H, PROV_DE_L = 30.0, 6.0
PROV_DPRIME_H, PROV_DPRIME_L = 4.3, 1.0      # provisional sound H / L (d') used while the colour dimension is being calibrated
SND_SNR_DB = 0.0             # speech-shaped noise on EVERY sound at this SNR (dB), the whole session; None = clean tokens.
                             # 0 dB since 2026-12-09 (DECISIONS 38); +3 dB from 2026-11-26 (DECISIONS 27; mechanism in DECISIONS 24). Noise seed per presentation = sft_noise.seed_for(...), logged in snd_seed_*.
# ---- retro-cue (2026-12-31): everything the cue adds. The researcher decided: a cue before the probe, in the form of the
# GRT retro-cue (a grey shape + a noise alone), valid / invalid / no-cue probes, noise kinds "steady" and "pulsing".
# The values below are DEFAULTS AWAITING THE RESEARCHER unless a line says otherwise. ----
PROCEDURE = "retro_cue"      # written into every main-task row; SFT_WM_nochange_EN.py writes no such column
CUE_DUR = 1.0                # s, DEFAULT: the cue interval between the fixation and the probe (the GRT retro-cue program uses the same value)
CUE_MIX = dict(valid=2, invalid=1, none=1)   # DEFAULT: valid : invalid : none; one deck of these per condition name (next_cue_type)
PROBE_FORM = "as_studied"    # DEFAULT. "as_studied": the probe's colour is drawn in the probed pair's shape and its sound is mixed with
                             #   the probed pair's noise kind (the researcher's GRT figure draws the probe in the studied item's shape).
                             # "neutral": the colour is drawn as a diamond (the square turned 45 degrees) and the sound is in steady
                             #   noise, so that the probe itself carries neither cue feature.
SHAPES = ("square", "circle")   # the two shapes of a set's two pairs. DEFAULT size: the circle's diameter = the square's side (100 px)
CUE_COLOUR = "#808080"       # DEFAULT: the grey of the cue's shape
CUE_NOISE_SR = 16000         # Hz: sample rate of the cue's noise file. The noise has no energy above 8 kHz (sft_noise's spectrum ends
                             # there) and the syllable files are at 15000-15500 Hz; the online page uses the same value (same bytes).
# Wording the participant reads (the researcher's to change). MAIN_TEXT is the first page of part 3.
PROBE_FORM_TEXT = dict(as_studied="", neutral="In each question the colour is shown as a diamond: only the colour itself matters.\n\n")
MAIN_TEXT = ("Part 3 of 3: the main task. First, a short practice.\n\n"
             "Each round starts the same way: two colours and two sounds to remember. One colour is a square and the other a circle. "
             "One sound comes in a steady noise and the other in a pulsing noise.\n\n"
             "Then you will answer sixteen questions in a row. Before most questions a grey shape appears together with a short noise. "
             "They usually, but not always, point to the colour that had that shape and the sound that had that kind of noise. "
             "Sometimes there is no grey shape and no noise.\n\n"
             "Then one colour-and-sound pair follows. Answer about THAT pair:\n"
             "Both the same as before: press Y.   Anything different: press N.\n\n"
             "{probe_form}Feedback is shown during practice only.\n\nPress the space bar to begin.")
if PROBE_FORM not in PROBE_FORM_TEXT:
    raise SystemExit(f"PROBE_FORM is {PROBE_FORM!r}: use 'as_studied' or 'neutral'")
if SND_SNR_DB is None:
    raise SystemExit("SND_SNR_DB is None: the retro-cue needs the noise (its two kinds are what the cue plays)")
if QUICK:
    FIT_KW = dict(tune=300, draws=300, chains=2, nuts_sampler="nutpie")
    N_BLOCKS, SETS_PER_BLOCK, N_PRACTICE_SETS = 1, 3, 1

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
from adaptive_vawm_EN import (CALIB_BIAS, CALIB_LINK, CALIB_PLATEAU, LEVELS_AUDIO, LEVELS_COLOUR,  # noqa: E402
                           TALKERS, audio_x, delta_e, find_colour_at, fit_points, foil_for,
                           lab_to_hex, load_dprime, load_full_package, random_target,
                           sound_file, to_model_units)
import sft_noise  # noqa: E402
NOISE_KINDS = sft_noise.sa.NOISE_KINDS      # ("steady", "pulsing"): one source, snr_audio.py
DPRIME = load_dprime()
CONSONANTS = sorted(DPRIME)
rng = np.random.default_rng()

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
if not ROBOT:
    from psychopy import core, event, gui, sound, visual
    from psychopy.hardware import keyboard

    # Audio output device: handled by audio_pick.py (list devices, open for real, prefer headphones).
    # On a new machine run `python audio_pick.py` first. Name the device with --audio-device "NAME",
    # the environment variable VAWM_AUDIO_DEVICE, or `python audio_pick.py --set "NAME"`.
    # --require-headphones stops instead of falling back to speakers; --list-audio only prints the devices.
    from audio_pick import setup_from_argv
    AUDIO = setup_from_argv(sys.argv)

    exp = {"participant": "", "session": "001"}
    if not gui.DlgFromDict(exp, title="VAWM retro-cue").OK:
        core.quit()
    SUBJ = exp["participant"]
    exp["audio_device"] = AUDIO["name"]      # saved in every data row
    from psychopy import data as _pdata, logging as _plog
    thisExp = _pdata.ExperimentHandler(name="SFT_WM_retrocue", extraInfo=dict(exp),
                                       dataFileName=f"data/{SUBJ}_SFT_WM_retrocue_{_pdata.getDateStr()}",
                                       savePickle=True, saveWideText=True)
    _plog.LogFile(thisExp.dataFileName + ".log", level=_plog.EXP)
    MIX = None if SND_SNR_DB is None else sft_noise.NoiseMixer(f"data/{SUBJ}_snr", SND_SNR_DB)
    win = visual.Window(fullscr=True, color="black", units="pix")
    fix = visual.TextStim(win, text="+", height=40, color="white")
    msg = visual.TextStim(win, text="", height=28, color="white", wrapWidth=1000,
                          alignText="left", anchorHoriz="center")
    patch_l = visual.Rect(win, width=100, height=100, pos=(-200, 0), colorSpace="hex", lineColor="black")   # no visible frame: same as the background (2026-11-24, DECISIONS 26)
    patch_r = visual.Rect(win, width=100, height=100, pos=(200, 0), colorSpace="hex", lineColor="black")   # no visible frame: same as the background (2026-11-24, DECISIONS 26)
    patch_c = visual.Rect(win, width=100, height=100, pos=(0, 0), colorSpace="hex", lineColor="black")   # no visible frame: same as the background (2026-11-24, DECISIONS 26)
    # retro-cue: the same three places as circles (diameter = the square's side), the probe's neutral form, and the cue's grey shapes
    circ_l = visual.Circle(win, radius=50, pos=(-200, 0), colorSpace="hex", lineColor="black")
    circ_r = visual.Circle(win, radius=50, pos=(200, 0), colorSpace="hex", lineColor="black")
    circ_c = visual.Circle(win, radius=50, pos=(0, 0), colorSpace="hex", lineColor="black")
    diam_c = visual.Rect(win, width=100, height=100, pos=(0, 0), ori=45, colorSpace="hex", lineColor="black")    # PROBE_FORM "neutral": the square turned 45 degrees
    STIM_L = dict(square=patch_l, circle=circ_l)
    STIM_R = dict(square=patch_r, circle=circ_r)
    STIM_C = dict(square=patch_c, circle=circ_c, diamond=diam_c)
    CUE_STIM = dict(square=visual.Rect(win, width=100, height=100, pos=(0, 0), colorSpace="hex", fillColor=CUE_COLOUR, lineColor="black"),
                    circle=visual.Circle(win, radius=50, pos=(0, 0), colorSpace="hex", fillColor=CUE_COLOUR, lineColor="black"))
    snd = sound.Sound("A", secs=1, stereo=True, hamming=True)
    clock = core.Clock()
    kb = keyboard.Keyboard(clock=clock)

    def show(text):
        msg.text = text
        msg.draw()
        win.flip()
        if "escape" in event.waitKeys(keyList=["space", "escape"]):
            core.quit()

    def present(draw, secs, play=None, play_secs=1):
        if play:
            snd.setSound(play, secs=play_secs, hamming=True)
            snd.play()
        t0 = core.getTime()
        while core.getTime() - t0 < secs:
            if draw:
                draw()
            win.flip()
            if kb.getKeys(["escape"]):
                core.quit()
        if play:
            snd.stop()

    def study(c1, c2, s1, s2, shape1="square", shape2="square"):
        """Study phase: fixation .3 → left colour 1 s → right colour 1 s → sound 1 → sound 2 (once per set in the main task, followed by 16 probes).
        retro-cue: colour 1 is drawn in shape1 and colour 2 in shape2 (the calibration passes nothing: squares). The noise kind is already in the files s1 / s2."""
        present(fix.draw, 0.3)
        left, right = STIM_L[shape1], STIM_R[shape2]
        left.fillColor = c1
        present(left.draw, 1.0)
        right.fillColor = c2
        present(right.draw, 1.0)
        present(None, 1.0, play=s1)
        present(None, 1.0, play=s2)

    def resp_keys():
        """The y / n keys pressed since probe onset, earliest first. PsychoPy 2026's getKeys(waitRelease=False) returns only keys still held down and waitRelease=True only released ones; a quick press is released before it is polled, so both are queried (2026-11-03: presses of n were logged as no response)."""
        keys = kb.getKeys(["y", "n"], waitRelease=False) + kb.getKeys(["y", "n"], waitRelease=True)
        return sorted(keys, key=lambda k: k.rt)

    def cue_interval(cue):
        """retro-cue: the interval between the fixation and the probe, CUE_DUR long for every cue type.
        valid / invalid: the grey shape on the centre and the noise alone (no syllable), both for the whole interval.
        none: the fixation cross stays and nothing is played (DEFAULT: what fills this interval is not decided)."""
        if cue["type"] == "none":
            present(fix.draw, CUE_DUR)
        else:
            present(CUE_STIM[cue["shape"]].draw, CUE_DUR, play=cue["sound"], play_secs=CUE_DUR)

    def probe_trial(probe_col, probe_snd, cue=None, shape="square"):
        """Probe: fixation .3 → [retro-cue: cue interval] → colour+sound 1 s → wait for y/n; returns (key, reaction time). Keys are collected from probe onset (RT counts from onset); the probe always stays 1 s, and only if nothing was pressed does the wait continue to RESP_WINDOW.
        cue=None (the calibration): no cue interval at all, the trial of SFT_WM_nochange_EN.py. shape: how the probe's colour is drawn."""
        present(fix.draw, 0.3)
        if cue is not None:
            cue_interval(cue)
        probe_stim = STIM_C[shape]
        probe_stim.fillColor = probe_col
        kb.clearEvents()
        clock.reset()
        snd.setSound(probe_snd, secs=1, hamming=True)
        snd.play()
        keys = []
        while clock.getTime() < 1.0:
            probe_stim.draw()
            win.flip()
            if kb.getKeys(["escape"]):
                core.quit()
            keys = keys or resp_keys()
        snd.stop()
        while not keys and clock.getTime() < RESP_WINDOW:
            win.flip()
            keys = resp_keys()
            if kb.getKeys(["escape"]):
                core.quit()
        return (keys[0].name, keys[0].rt) if keys else (None, None)

    def one_trial(c1, c2, s1, s2, probe_col, probe_snd):
        """For calibration: one study + one probe (calibration re-studies on every trial)."""
        study(c1, c2, s1, s2)
        return probe_trial(probe_col, probe_snd)

    def feedback(text):
        msg.text = text
        present(msg.draw, 0.8)

    def record(row):
        for k, v in row.items():
            thisExp.addData(k, v)
        thisExp.nextEntry()

else:
    SUBJ = "robot"
    MIX = None                    # the robot never plays a sound; seeds are still computed and logged
    from scipy.stats import norm

    def show(text):
        print("[screen]", text.split("\n")[0])

    def record(row):
        pass

    def study(c1, c2, s1, s2, shape1="square", shape2="square"):
        pass

    def probe_trial(probe_col, probe_snd, _info=None, cue=None, shape="square"):
        return one_trial(None, None, None, None, probe_col, probe_snd, _info=_info)      # the robot does not see the cue: its answers do not depend on the cue type

    def feedback(text):
        pass

    load_full_package()
    from adaptivesft.race import lnrm_random

    def one_trial(c1, c2, s1, s2, probe_col, probe_snd, _info=None):
        dim, x, is_match, other = _info
        if other != "T":
            return ("y" if rng.uniform() < 0.10 else "n"), 0.9
        if is_match:
            return ("n" if rng.uniform() < 0.10 else "y"), 0.8
        u = to_model_units(dim, x)
        # same/different observer: at zero difference "same" leads by 1.0 (b0), so P(different) is at the floor, not 50 % (DECISIONS 25)
        rt, correct = lnrm_random([-1.0 + 1.0 * u - 0.12 * u * u], 1.0, 0.5, 0.2, rng)
        return ("n" if correct[0] == 1 else "y"), float(rt[0])

os.makedirs("data", exist_ok=True)


def snd_path(wav, *tag, kind="steady"):
    """(path to play, noise seed) for one presentation; kind = the noise kind it is mixed with (retro-cue; the seed does not depend on it). Seed = sft_noise.seed_for(*tag): fixed per trial and slot, the
    same for every participant, different between the studied item and the probe (DECISIONS 24). Clean session: the
    token itself, seed still logged."""
    seed = sft_noise.seed_for(*tag)
    return (wav if MIX is None else MIX.render(wav, seed, kind)), seed


# ════════════════════════════════════════════════════════════════════════════════
# retro-cue: the rules, as plain functions (no window needed; tests/test_sft_retrocue_lab.py runs them from this file)
# ════════════════════════════════════════════════════════════════════════════════
def pair_features():
    """Per set: the shape and the noise kind of each pair. Pair 1 draws one of the two, pair 2 gets the other; the
    shape and the kind are two independent draws."""
    a, b = int(rng.integers(2)), int(rng.integers(2))
    return dict(shape1=SHAPES[a], shape2=SHAPES[1 - a], kind1=NOISE_KINDS[b], kind2=NOISE_KINDS[1 - b])


CUE_DECKS = {}


def next_cue_type(cond_name):
    """The cue type of the next probe of this condition (AA, HA, ...): dealt from that condition's own shuffled deck of
    CUE_MIX (2 valid, 1 invalid, 1 none), refilled when empty. So every 4 probes of one condition hold exactly the mix,
    and no cell of the double-factorial design can end up with more valid cues than another."""
    deck = CUE_DECKS.setdefault(cond_name, [])
    if not deck:
        deck.extend(t for t, n in CUE_MIX.items() for _ in range(n))
        rng.shuffle(deck)
    return deck.pop()


def cue_for(cue_type, probed_pair, st):
    """(cue_pair, cue_shape, cue_kind) of a probe. valid: the probed pair; invalid: the other pair; none: nothing.
    Shape and kind are always taken from the SAME pair."""
    if cue_type == "none":
        return "", "", ""
    pair = probed_pair if cue_type == "valid" else 3 - probed_pair
    return pair, st[f"shape{pair}"], st[f"kind{pair}"]


def probe_form(probed_pair, st):
    """(shape, noise kind) of the probe itself, by PROBE_FORM."""
    if PROBE_FORM == "as_studied":
        return st[f"shape{probed_pair}"], st[f"kind{probed_pair}"]
    return "diamond", "steady"


def cue_sound(kind, *tag):
    """(path to play, noise seed) of one cue's noise: sft_noise.noise_alone, CUE_DUR long, its own seed
    (seed_for("cue", block, set, probe)), so no cue repeats the noise sample of a studied sound or of a probe.
    The robot plays nothing: the seed is still computed and logged."""
    seed = sft_noise.seed_for("cue", *tag)
    if MIX is None:
        return None, seed
    path = os.path.join(MIX.outdir, f"cue_{kind}_{seed}.wav")
    if not os.path.exists(path):
        sft_noise.sa.write_wav(path, *sft_noise.noise_alone(kind, CUE_DUR, seed, sr=CUE_NOISE_SR))
    return path, seed


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def foil_near(cons, dprime, avoid=()):
    """Among the foil consonants of the target (never one in avoid: the studied consonants), the one whose d' is closest to dprime."""
    return foil_for(DPRIME, cons, dprime, avoid)[0]


def two_targets():
    """Draw two target colours (>= 20 ΔE apart), two different consonants, and one talker each."""
    t1 = random_target(rng)
    t2 = random_target(rng, avoid=[t1])
    s1, s2 = rng.choice(CONSONANTS, 2, replace=False)
    k1, k2 = rng.choice(TALKERS, 2)
    return t1, t2, str(s1), str(s2), str(k1), str(k2)

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
def run_calib_trial(dim, x, other, fixed, fixed_cols, tag):
    """Run one calibration trial: draw targets, decide is_match / other, find the probe colour+sound, call one_trial; shared by the warm-up and the 72 real trials, returns one data row (without trial number)."""
    t1, t2, s1, s2, k1, k2 = two_targets()
    if not OTHER_TARGETS_CHANGE:
        if dim == "colour":
            s1, s2, k1, k2 = fixed[2], fixed[3], fixed[4], fixed[5]
        else:
            t1, t2 = fixed[0], fixed[1]
    which = int(rng.integers(2))
    target_col = [t1, t2][which]
    target_snd, talker = [s1, s2][which], [k1, k2][which]
    is_match = x is None
    answer_same = is_match and other == "T"
    if dim == "colour":
        if is_match:
            probe_lab = target_col
        else:
            probe_lab = find_colour_at(target_col, x, rng)
            if probe_lab is None:
                probe_lab = target_col
        x_actual = delta_e(target_col, probe_lab)
        probe_col = lab_to_hex(probe_lab)
        if other == "T":
            probe_snd = sound_file(talker, target_snd)
        else:
            probe_snd = sound_file(talker, foil_near(target_snd, PROV_DPRIME_H if other == "H" else PROV_DPRIME_L, (s1, s2)))
    else:
        if is_match:
            foil, dprime = target_snd, 0.0
        else:
            foil, dprime = foil_for(DPRIME, target_snd, x, avoid=(s1, s2))
        x_actual = audio_x(dprime)
        probe_snd = sound_file(talker, foil)
        if other == "T":
            probe_col = lab_to_hex(target_col)
        elif (which, other) in fixed_cols:
            probe_col = fixed_cols[(which, other)]
        else:
            lab = find_colour_at(target_col, PROV_DE_H if other == "H" else PROV_DE_L, rng)
            probe_col = lab_to_hex(lab if lab is not None else target_col)
    p1, seed1 = snd_path(sound_file(k1, s1), *tag, "s1")
    p2, seed2 = snd_path(sound_file(k2, s2), *tag, "s2")
    pp, seedp = snd_path(probe_snd, *tag, "probe")
    args = (lab_to_hex(t1), lab_to_hex(t2), p1, p2, probe_col, pp)
    key, rt = one_trial(*args, _info=(dim, x_actual, answer_same, other)) if ROBOT else one_trial(*args)
    correct = None if key is None else int(key == ("y" if answer_same else "n"))
    return dict(dim=dim, is_match=int(is_match), x_planned=x, x=round(x_actual, 3), other=other,
                probe_col=probe_col, probe_snd=probe_snd, key=key, rt=rt, correct=correct,
                snd_snr_db=SND_SNR_DB, snd_seed_s1=seed1, snd_seed_s2=seed2, snd_seed_probe=seedp)


def calibrate(dim, log_rows):
    levels = LEVELS_COLOUR if dim == "colour" else LEVELS_AUDIO
    easiest = levels[-1]
    warmup_plan = [(None, "T"), (easiest, "T")] * (N_WARMUP // 2)
    plan = [(x, "T") for x in levels for _ in range(N_PER_LEVEL)]
    plan += [(None, "T")] * int(round(len(plan) * P_MATCH / (1 - P_MATCH)))
    plan += [(rng.choice(levels + [None]), lev) for lev in ["H", "L"] * (N_FILLER // 2)]
    plan = [(None if x is None else float(x), o) for x, o in plan]
    rng.shuffle(plan)

    n_total = len(plan)
    show((f"Part 1 of 3: colour calibration ({n_total} trials)" if dim == "colour"
          else f"Part 2 of 3: sound calibration ({n_total} trials)") +
         "\n\nOn each trial you will first see two coloured squares and hear two speech sounds. "
         "Try to remember them. Then one colour will appear together with one sound.\n\n"
         "Did this colour AND this sound both appear a moment ago?\n"
         "   Y = yes, both of them did.      N = no, at least one of them is different.\n\n"
         f"First, {N_WARMUP} practice trials with feedback. Then {n_total} trials without feedback.\n\n"
         "Answer as quickly and as accurately as you can.\n\nPlease press Y or N on EVERY trial, even when you are not sure. "
         "A trial without a response cannot be used.\n\n"
         "Press the space bar to begin.")
    fixed = two_targets()
    fixed_cols = {}
    if not OTHER_TARGETS_CHANGE and dim == "audio":
        for wi, tcol in enumerate(fixed[:2]):
            for lev, de in (("H", PROV_DE_H), ("L", PROV_DE_L)):
                lab = find_colour_at(tcol, de, rng)
                fixed_cols[(wi, lev)] = lab_to_hex(lab if lab is not None else tcol)

    for i, (x, other) in enumerate(warmup_plan, 1):
        row = run_calib_trial(dim, x, other, fixed, fixed_cols, ("warmup", dim, i))
        feedback("No response" if row["key"] is None else ("Correct" if row["correct"] else "Wrong"))
        record(dict(phase=f"warmup_{dim}", trial=i, is_match=row["is_match"], x=row["x"], other=row["other"],
                    key=row["key"], rt=row["rt"], correct=row["correct"]))
    show("Practice done. From now on there is no feedback.\n\nPress the space bar to continue.")

    for i, (x, other) in enumerate(plan, 1):
        row = run_calib_trial(dim, x, other, fixed, fixed_cols, ("calib", dim, i))
        log_rows.append(dict(dim=row["dim"], trial=i, is_match=row["is_match"], x_planned=row["x_planned"],
                             x=row["x"], other=row["other"], probe_col=row["probe_col"], probe_snd=row["probe_snd"],
                             key=row["key"], rt=row["rt"], correct=row["correct"], snd_snr_db=row["snd_snr_db"],
                             snd_seed_s1=row["snd_seed_s1"], snd_seed_s2=row["snd_seed_s2"], snd_seed_probe=row["snd_seed_probe"]))
        write_csv(f"data/{SUBJ}_retrocue_calib_trials.csv", log_rows)
        record(dict(phase=f"calib_{dim}", **log_rows[-1]))

    if not ROBOT:
        msg.text = "Calculating... this takes about a minute. Please wait."
        msg.draw(); win.flip()
    else:
        print("  fitting...")
    use = [r for r in log_rows if r["dim"] == dim and r["other"] == "T" and not r["is_match"] and r["key"] is not None
           and RT_MIN <= r["rt"] <= RT_MAX]
    t0 = time.time()
    res = fit_points([r["x"] for r in use], [r["rt"] for r in use], [r["correct"] for r in use], dim, levels, FIT_KW)
    high, low, in_range = res["high"], res["low"], res["in_range"]
    for w in res["warnings"]:
        print(f"  ⚠ [{dim}] {w}")
    aa = [r["key"] == "n" for r in log_rows if r["dim"] == dim and r["other"] == "T" and r["is_match"] and r["key"] is not None]
    out = dict(dim=dim, high=float(high), low=float(low), in_range=in_range,
               false_alarm=float(np.mean(aa)) if aa else None,
               n_used=len(use), fit_seconds=round(time.time() - t0), warnings=list(res["warnings"]),
               extra=dict(res["extra"]))
    if dim == "audio":
        out["extra"]["dprime_high"] = float(high)
        out["extra"]["dprime_low"] = float(low)
    print(f"[{dim}] H={out['high']:.2f} L={out['low']:.2f} in_range={in_range} FA={out['false_alarm']} "
          f"fit {out['fit_seconds']}s {out['warnings']}")
    if not ROBOT and not in_range:
        show(f"Note for the experimenter: the {dim} calibration fell outside the tested range "
             "and was clipped. Please write this down.\n\nPress the space bar to continue.")
    return out

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
def make_study_set(calib):
    de_h, de_l = calib["colour"]["high"], calib["colour"]["low"]
    dp_h, dp_l = calib["audio"]["extra"]["dprime_high"], calib["audio"]["extra"]["dprime_low"]
    for _ in range(200):
        t1, t2, s1, s2, k1, k2 = two_targets()
        cols = [find_colour_at(t, de, rng) for t in (t1, t2) for de in (de_h, de_l)]
        if all(c is not None for c in cols):
            break
    else:
        raise RuntimeError("no in-gamut colours found at ΔE_H / ΔE_L")
    h1, l1, h2, l2 = cols

    return dict(
        color1_target=lab_to_hex(t1), color1_H=lab_to_hex(h1), color1_L=lab_to_hex(l1),
        color2_target=lab_to_hex(t2), color2_H=lab_to_hex(h2), color2_L=lab_to_hex(l2),
        audio1_target_file=sound_file(k1, s1), audio1_H_file=sound_file(k1, foil_near(s1, dp_h, (s1, s2))),
        audio1_L_file=sound_file(k1, foil_near(s1, dp_l, (s1, s2))),
        audio2_target_file=sound_file(k2, s2), audio2_H_file=sound_file(k2, foil_near(s2, dp_h, (s1, s2))),
        audio2_L_file=sound_file(k2, foil_near(s2, dp_l, (s1, s2))),
    )

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
COND = {
    0: ("AA", "color1_target", "audio1_target_file"), 1: ("AA", "color2_target", "audio2_target_file"),
    2: ("HA", "color1_target", "audio1_H_file"),      3: ("HA", "color2_target", "audio2_H_file"),
    4: ("LA", "color1_target", "audio1_L_file"),      5: ("LA", "color2_target", "audio2_L_file"),
    6: ("AH", "color1_H", "audio1_target_file"),      7: ("AH", "color2_H", "audio2_target_file"),
    8: ("HH", "color1_H", "audio1_H_file"),           9: ("HH", "color2_H", "audio2_H_file"),
    10: ("LH", "color1_L", "audio1_H_file"),          11: ("LH", "color2_L", "audio2_H_file"),
    12: ("AL", "color1_L", "audio1_target_file"),     13: ("AL", "color2_L", "audio2_target_file"),
    14: ("HL", "color1_H", "audio1_L_file"),          15: ("HL", "color2_H", "audio2_L_file"),
    16: ("LL", "color1_L", "audio1_L_file"),          17: ("LL", "color2_L", "audio2_L_file"),
}


def set_probes():
    """The 16 probes of one set: AA x4, HA / LA / AH / AL x2 each, HH / LH / HL / LL x1 each, each probing target 1 or 2 at random, shuffled.
    = Table 3 of Houpt, Blaha, McIntire, Havig & Townsend (2014) (16 cells at 1/16) with the target collapsed to one level:
    AxA 4/16, single distractor 2/16 each, double distractor 1/16 each (the AND column of the paper's Table 2).
    SIC / MIC use the "n" RTs of the four double-distractor cells; a session of 6 blocks x 14 sets gives 84 per cell."""
    plan = [(0, 1)] * 4 + [(2, 3), (4, 5), (6, 7), (12, 13)] * 2 + [(8, 9), (10, 11), (14, 15), (16, 17)]
    c = [int(rng.choice(p)) for p in plan]
    rng.shuffle(c)
    return c


def run_sets(n_sets, block, calib, rows, with_feedback):
    for s in range(1, n_sets + 1):
        st = make_study_set(calib)
        st.update(pair_features())                         # retro-cue: shape1 / shape2 / kind1 / kind2 of this set
        p1, st["snd_seed_s1"] = snd_path(st["audio1_target_file"], "study", block, s, "s1", kind=st["kind1"])
        p2, st["snd_seed_s2"] = snd_path(st["audio2_target_file"], "study", block, s, "s2", kind=st["kind2"])
        st["snd_snr_db"] = SND_SNR_DB
        study(st["color1_target"], st["color2_target"], p1, p2, st["shape1"], st["shape2"])
        for p, cond in enumerate(set_probes(), 1):
            name, col_key, snd_key = COND[cond]
            probe_col, probe_snd = st[col_key], st[snd_key]
            # retro-cue: which pair this probe tests (COND: even numbers show colour1 / audio1 stimuli, odd ones colour2 / audio2), its cue, its own form
            probed_pair = 1 + cond % 2
            cue_type = next_cue_type(name)
            cue_pair, cue_shape, cue_kind = cue_for(cue_type, probed_pair, st)
            probe_shape, probe_kind = probe_form(probed_pair, st)
            cue_snd, cue_seed = cue_sound(cue_kind, block, s, p) if cue_type != "none" else (None, "")
            cue = dict(type=cue_type, shape=cue_shape, sound=cue_snd)
            pp, seedp = snd_path(probe_snd, "probe", block, s, p, kind=probe_kind)
            key, rt = (probe_trial(probe_col, pp, _info=("colour", 20.0 if name != "AA" else 0.0, name == "AA", "T"), cue=cue, shape=probe_shape)
                       if ROBOT else probe_trial(probe_col, pp, cue=cue, shape=probe_shape))
            correct = None if key is None else int(key == ("y" if name == "AA" else "n"))
            if with_feedback:
                feedback("No response" if key is None else ("Correct" if correct else "Wrong"))
            row = dict(participant=SUBJ, block=block, set=s, probe=p, condition=cond, cond_name=name,
                       targetCol=probe_col, targetAud=probe_snd, correct=correct, col_level=(col_key[7] if col_key[7] in "HL" else "A"), snd_level=(snd_key[7] if snd_key[7] in "HL" else "A"))   # A / H / L of the probe's colour and sound, read off the stimulus column: cond_name's letter order is not one rule (DECISIONS 37)
            row["ResponseBox.keys"] = key
            row["ResponseBox.rt"] = rt
            row["snd_seed_probe"] = seedp
            row.update(procedure=PROCEDURE, cue_type=cue_type, cue_pair=cue_pair, cue_shape=cue_shape, cue_kind=cue_kind, cue_dur=CUE_DUR,
                       snd_seed_cue=cue_seed, probed_pair=probed_pair, probe_form=PROBE_FORM, probe_shape=probe_shape, probe_kind=probe_kind)
            row.update(st)                                 # the set's twelve stimuli, its seeds, and shape1 / shape2 / kind1 / kind2
            rows.append(row)
            write_csv(f"data/{SUBJ}_retrocue_main.csv", rows)
            record(dict(phase="practice" if block == 0 else "main", **row))

# ════════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════════
calib_rows = []
colour = calibrate("colour", calib_rows)
audio = calibrate("audio", calib_rows)
calib = dict(info=dict(participant=SUBJ, method=f"lnrm_{CALIB_LINK}{'+b0' if CALIB_BIAS else ''}", rule=f"L = 50 % point, H = plateau {CALIB_PLATEAU:g} (DECISIONS 25)"),
             colour=colour, audio=audio)
with open(f"data/{SUBJ}_retrocue_calib.json", "w", encoding="utf-8") as f:
    json.dump(calib, f, ensure_ascii=False, indent=2)

main_rows = []
show(MAIN_TEXT.format(probe_form=PROBE_FORM_TEXT[PROBE_FORM]))
run_sets(N_PRACTICE_SETS, 0, calib, main_rows, with_feedback=True)
CUE_DECKS.clear()      # retro-cue: the main task starts with full decks, so its counts per condition do not depend on the practice
for b in range(1, N_BLOCKS + 1):
    show(f"Main task: block {b} of {N_BLOCKS}\n\nSame rules as the practice. There is no feedback from now on.\n\n"
         "Answer as quickly and as accurately as you can.\n\nPress the space bar to begin.")
    run_sets(SETS_PER_BLOCK, b, calib, main_rows, with_feedback=False)
show("That is the end of the experiment. Thank you very much!\n\nPress the space bar to finish.")
print("done:", f"data/{SUBJ}_retrocue_calib.json", f"data/{SUBJ}_retrocue_main.csv")
if not ROBOT:
    thisExp.saveAsWideText(thisExp.dataFileName + ".csv")
    thisExp.saveAsPickle(thisExp.dataFileName)
    _plog.flush()
    win.close()
    core.quit()
