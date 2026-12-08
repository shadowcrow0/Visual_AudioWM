"""Build the ONLINE version of the SFT calibration stage (online/sft_calib/): the colour calibration and the sound
calibration of SFT_WM_nochange_EN.py, nothing after them, as a fixed plan with every sound pre-mixed.

    python online/make_sft_calib_stimuli.py              # writes sft_calib/stim/*.wav and sft_calib/conditions.json
    python online/pack_stimuli.py sft_calib              # stim/ -> bundles/
    python online/check_pavlovia_deploy.py --pilot sft_calib --write-manifest

Why this exists (DECISIONS 31): the calibration is the step the experiment stands on, and it has been run on three
people. The plan is to collect it alone, online, from about ten participants and ask of each: did the model find a low
and a high level inside the tested range? The model fit does not run in the browser (PyMC); the page only collects the
trials, and online/fit_sft_calib.py fits them afterwards with the lab's own fit_points().

What is the lab's, unchanged: the levels (adaptive_vawm_EN.LEVELS_COLOUR / LEVELS_AUDIO), the plan of one dimension
(N_PER_LEVEL trials at each level, matches in the proportion P_MATCH, N_FILLER fillers whose OTHER dimension differs
at the provisional H / L), how a trial is built from a level (SFT_WM_nochange_EN.py:248 run_calib_trial, mirrored in
calib_trial below with the same helper functions), the session SNR (SND_SNR_DB) and the noise seeds
(sft_noise.seed_for(phase, dim, trial, slot): the files are the ones the lab would have mixed for that trial).
The lab script cannot be imported (it opens a window when it loads), so its header constants are READ from the file
(lab_constants) instead of being copied: change them there and rebuild.

What differs from the lab, on purpose:
- Trial counts (the researcher's choice, 2026-12-06: a session of about 25 minutes, 30 practice trials are enough,
  the calibration is what needs the trials):
    warm-up with feedback   30 per dimension   (lab: N_WARMUP = 10)
    trials per level         8                 (lab: N_PER_LEVEL = 5)  -> 48 "different" trials per dimension, lab 30
  Matches follow from P_MATCH (16 instead of 10) and the 8 fillers are unchanged: 72 calibration trials per dimension.
  With 8 per level the online data can also be cut down to the lab's 5 per level, to ask what the lab's amount of data
  would have given for the same person. More practice than in the lab may lower the calibrated levels; compare with
  the lab sessions before treating online and lab values as the same thing.
- ONE plan for everybody (PLAN_SEED). In the lab every participant gets their own random target colours and
  consonants. Here the sounds must exist as files before the session, so all participants see the same targets; the
  order of the calibration trials is still shuffled per participant by the browser. Ten participants on one set of
  targets cannot say whether a failure is the participant's or this set's.
- No model fit and no "outside the range" note during the session.

The other thing online cannot do: colours. A browser on an unknown monitor does not show the Lab values the hex codes
stand for, so the colour LEVELS that come out are not the lab's. What the online data can answer is whether the
procedure converges, not what the numbers are.
"""
import ast
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import sft_noise  # noqa: E402
import make_snr_pilot_stimuli as snr_pilot  # noqa: E402   (headphone-check tones: same generator as the other online studies)
from adaptive_vawm_EN import (LEVELS_AUDIO, LEVELS_COLOUR, TALKERS, audio_x, delta_e, find_colour_at, foil_for,  # noqa: E402
                              lab_to_hex, load_dprime, random_target, sound_file)

N_WARMUP_ONLINE = 30            # per dimension; the lab's N_WARMUP is 10 (see the docstring)
N_PER_LEVEL_ONLINE = 8          # the lab's N_PER_LEVEL is 5
PLAN_SEED = 20261206
# The double-factorial part (DFP, researcher 2026-12-08: "the online test must also have the nine pairings"): the lab's
# main task (SFT_WM_nochange_EN.py:409 set_probes, :420 run_sets) with a handful of sets. One set = one study (two
# colours, two sounds) followed by 16 probes that cover the nine colour x sound pairings (A = the studied one, H = a
# clearly different foil, L = a slightly different foil): AA x4, HA / LA / AH / AL x2 each, HH / LH / HL / LL x1 each.
# The lab takes H and L from the participant's own calibration fit; that fit runs offline (PyMC), so the page cannot
# have it. Online the levels are the lab's PROVISIONAL ones (PROV_DE_H / _L, PROV_DPRIME_H / _L), the same for everyone.
N_DFP_PRACTICE_SETS = 1         # with feedback; the lab's N_PRACTICE_SETS is 2
N_DFP_SETS = 4                  # without feedback; the lab runs 6 blocks x 14 sets. 4 sets = 4 trials per double-distractor cell:
                                # enough to see the task and check the data, far too few for SIC / MIC
DFP_SEED = PLAN_SEED + 2        # its own generator: adding or changing this part never changes the calibration plan
DFP_PLAN_LINE = "plan = [(0, 1)] * 4 + [(2, 3), (4, 5), (6, 7), (12, 13)] * 2 + [(8, 9), (10, 11), (14, 15), (16, 17)]"   # set_probes, checked by the test
OUT = os.path.join(HERE, "sft_calib")
STIM = os.path.join(OUT, "stim")
LAB_SCRIPT = os.path.join(ROOT, "SFT_WM_nochange_EN.py")
WANTED = ("N_PER_LEVEL", "P_MATCH", "N_WARMUP", "N_FILLER", "RT_MIN", "RT_MAX", "RESP_WINDOW", "OTHER_TARGETS_CHANGE",
          "PROV_DE_H", "PROV_DE_L", "PROV_DPRIME_H", "PROV_DPRIME_L", "SND_SNR_DB", "COND", "PROBES_PER_SET", "N_PRACTICE_SETS")


def lab_constants():
    """The header constants of SFT_WM_nochange_EN.py, read from the file (first assignment of each name: the values
    before the `if QUICK:` override)."""
    out = {}
    for node in ast.parse(open(LAB_SCRIPT, encoding="utf-8").read()).body:
        if not isinstance(node, ast.Assign):
            continue
        tgt = node.targets[0]
        names = [tgt.id] if isinstance(tgt, ast.Name) else [e.id for e in getattr(tgt, "elts", []) if isinstance(e, ast.Name)]
        if not any(n in WANTED for n in names):
            continue
        val = eval(compile(ast.Expression(node.value), LAB_SCRIPT, "eval"), {"__builtins__": {}})
        for n, v in zip(names, val if len(names) > 1 else [val]):
            if n in WANTED and n not in out:
                out[n] = v
    missing = [n for n in WANTED if n not in out]
    if missing:
        raise SystemExit(f"{LAB_SCRIPT}: could not read {missing}")
    return out


K = lab_constants()
DPRIME = load_dprime()
CONSONANTS = sorted(DPRIME)


def two_targets(rng):
    """SFT_WM_nochange_EN.py:238 two_targets."""
    t1 = random_target(rng)
    t2 = random_target(rng, avoid=[t1])
    s1, s2 = rng.choice(CONSONANTS, 2, replace=False)
    k1, k2 = rng.choice(TALKERS, 2)
    return t1, t2, str(s1), str(s2), str(k1), str(k2)


def calib_trial(rng, dim, x, other, fixed, fixed_cols, tag):
    """One calibration trial, built as SFT_WM_nochange_EN.py:248 run_calib_trial builds it (same statements, same order
    of random draws), up to the point where the lab plays it. Returns the row the page needs."""
    t1, t2, s1, s2, k1, k2 = two_targets(rng)
    if not K["OTHER_TARGETS_CHANGE"]:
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
            probe_snd = sound_file(talker, foil_for(DPRIME, target_snd, K["PROV_DPRIME_H"] if other == "H" else K["PROV_DPRIME_L"], (s1, s2))[0])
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
            lab = find_colour_at(target_col, K["PROV_DE_H"] if other == "H" else K["PROV_DE_L"], rng)
            probe_col = lab_to_hex(lab if lab is not None else target_col)
    snds = dict(s1=sound_file(k1, s1), s2=sound_file(k2, s2), probe=probe_snd)
    seeds = {slot: sft_noise.seed_for(*tag, slot) for slot in snds}
    return dict(dim=dim, is_match=int(is_match), x_planned=x, x=round(float(x_actual), 3), other=other, answer_same=int(answer_same), which=which,
                c1=lab_to_hex(t1), c2=lab_to_hex(t2), probe_col=probe_col,
                snd_s1=snds["s1"], snd_s2=snds["s2"], probe_snd=probe_snd,
                seed_s1=str(seeds["s1"]), seed_s2=str(seeds["s2"]), seed_probe=str(seeds["probe"]))        # strings: a browser rounds 64-bit integers


def study_set(rng, de_h, de_l, dp_h, dp_l):
    """SFT_WM_nochange_EN.py:373 make_study_set: two targets per dimension and, for each, the H and the L foil."""
    for _ in range(200):
        t1, t2, s1, s2, k1, k2 = two_targets(rng)
        cols = [find_colour_at(t, de, rng) for t in (t1, t2) for de in (de_h, de_l)]
        if all(c is not None for c in cols):
            break
    else:
        raise RuntimeError("no in-gamut colours found at dE_H / dE_L")
    h1, l1, h2, l2 = cols
    foil = lambda c, d: foil_for(DPRIME, c, d, (s1, s2))[0]                    # noqa: E731
    return dict(
        color1_target=lab_to_hex(t1), color1_H=lab_to_hex(h1), color1_L=lab_to_hex(l1),
        color2_target=lab_to_hex(t2), color2_H=lab_to_hex(h2), color2_L=lab_to_hex(l2),
        audio1_target_file=sound_file(k1, s1), audio1_H_file=sound_file(k1, foil(s1, dp_h)), audio1_L_file=sound_file(k1, foil(s1, dp_l)),
        audio2_target_file=sound_file(k2, s2), audio2_H_file=sound_file(k2, foil(s2, dp_h)), audio2_L_file=sound_file(k2, foil(s2, dp_l)))


def set_probes(rng):
    """SFT_WM_nochange_EN.py:409 set_probes: the 16 probes of one set as condition numbers (keys of COND), shuffled."""
    plan = [(0, 1)] * 4 + [(2, 3), (4, 5), (6, 7), (12, 13)] * 2 + [(8, 9), (10, 11), (14, 15), (16, 17)]
    c = [int(rng.choice(p)) for p in plan]
    rng.shuffle(c)
    return c


def dfp_plan(rng):
    """SFT_WM_nochange_EN.py:420 run_sets for block 0 (practice, with feedback) and block 1: every set with its 16 probes.
    Noise seeds as the lab's: seed_for("study", block, set, "s1" | "s2") and seed_for("probe", block, set, probe)."""
    lv = dict(de_h=K["PROV_DE_H"], de_l=K["PROV_DE_L"], dp_h=K["PROV_DPRIME_H"], dp_l=K["PROV_DPRIME_L"])
    sets = []
    for block, n in ((0, N_DFP_PRACTICE_SETS), (1, N_DFP_SETS)):
        for sidx in range(1, n + 1):
            st = study_set(rng, **lv)
            st.update(block=block, set=sidx, snd_seed_s1=str(sft_noise.seed_for("study", block, sidx, "s1")), snd_seed_s2=str(sft_noise.seed_for("study", block, sidx, "s2")))
            st["probes"] = []
            for pidx, cond in enumerate(set_probes(rng), 1):
                name, col_key, snd_key = K["COND"][cond]
                # col_level / snd_level say what the probe IS (A = the studied item, H / L = that foil), read off the stimulus
                # columns. cond_name is the lab's label and is NOT one rule: in HA LA AH AL the first letter is the sound,
                # in LH and HL the first letter is the colour (so inherited from archive/legacy_vawm_nobox/VAWM_nobox.py:1779, :1791).
                level = lambda key: "A" if key.endswith("target") or key.endswith("target_file") else key.replace("_file", "")[-1]   # noqa: E731
                st["probes"].append(dict(probe=pidx, condition=cond, cond_name=name, col_level=level(col_key), snd_level=level(snd_key),
                                         targetCol=st[col_key], targetAud=st[snd_key],
                                         answer_same=int(name == "AA"), snd_seed_probe=str(sft_noise.seed_for("probe", block, sidx, pidx))))
            sets.append(st)
    return lv, sets


def dim_plan(rng, dim):
    """SFT_WM_nochange_EN.py:299 calibrate, up to the fit: the warm-up and the plan of one dimension."""
    levels = LEVELS_COLOUR if dim == "colour" else LEVELS_AUDIO
    easiest = levels[-1]
    warmup_plan = [(None, "T"), (easiest, "T")] * (N_WARMUP_ONLINE // 2)
    plan = [(x, "T") for x in levels for _ in range(N_PER_LEVEL_ONLINE)]
    plan += [(None, "T")] * int(round(len(plan) * K["P_MATCH"] / (1 - K["P_MATCH"])))
    plan += [(rng.choice(levels + [None]), lev) for lev in ["H", "L"] * (K["N_FILLER"] // 2)]
    plan = [(None if x is None else float(x), o) for x, o in plan]
    rng.shuffle(plan)
    fixed = two_targets(rng)
    fixed_cols = {}
    if not K["OTHER_TARGETS_CHANGE"] and dim == "audio":
        for wi, tcol in enumerate(fixed[:2]):
            for lev, de in (("H", K["PROV_DE_H"]), ("L", K["PROV_DE_L"])):
                lab = find_colour_at(tcol, de, rng)
                fixed_cols[(wi, lev)] = lab_to_hex(lab if lab is not None else tcol)
    rows = []
    for phase, items in (("warmup", warmup_plan), ("calib", plan)):
        for i, (x, other) in enumerate(items, 1):
            r = calib_trial(rng, dim, x, other, fixed, fixed_cols, (phase, dim, i))
            r.update(phase=phase, row=i)
            rows.append(r)
    return rows


def main():
    if (sft_noise.NOISE_LEAD_MS, sft_noise.NOISE_TAIL_MS) != (150.0, 100.0):
        raise SystemExit("sft_noise lead / tail are not the experiment's 150 / 100 ms: something imported in this process changed them")
    snr = K["SND_SNR_DB"]
    if snr is None:
        raise SystemExit("SND_SNR_DB is None in the lab script: the online version pre-mixes noise and needs a value")
    os.makedirs(STIM, exist_ok=True)
    for f in os.listdir(STIM):                       # a rebuild must not leave files of an older plan behind (they would be packed)
        os.remove(os.path.join(STIM, f))
    rng = np.random.default_rng(PLAN_SEED)
    rows = dim_plan(rng, "colour") + dim_plan(rng, "audio")
    durs = []
    for r in rows:
        for slot in ("s1", "s2", "probe"):
            fn = f"{r['phase'][0]}_{r['dim']}_{r['row']:02d}_{slot}.wav"
            src = r["probe_snd"] if slot == "probe" else r[f"snd_{slot}"]
            sft_noise.rebuild(src, snr, int(r[f"seed_{slot}"]), os.path.join(STIM, fn))
            r[f"file_{slot}"] = "stim/" + fn
            with wave.open(os.path.join(STIM, fn)) as w:
                durs.append(w.getnframes() / w.getframerate())
    # ---- the double-factorial part: 2 studied sounds + 16 probes per set, each with its own noise ----
    dfp_levels, dfp_sets = dfp_plan(np.random.default_rng(DFP_SEED))
    for st in dfp_sets:
        todo = [("s1", st["audio1_target_file"], st["snd_seed_s1"], st), ("s2", st["audio2_target_file"], st["snd_seed_s2"], st)]
        todo += [(f"p{q['probe']:02d}", q["targetAud"], q["snd_seed_probe"], q) for q in st["probes"]]
        for slot, src, seed, where in todo:
            fn = f"d_b{st['block']}_s{st['set']:02d}_{slot}.wav"
            sft_noise.rebuild(src, snr, int(seed), os.path.join(STIM, fn))
            where["file" if slot.startswith("p") else f"file_{slot}"] = "stim/" + fn
            with wave.open(os.path.join(STIM, fn)) as w:
                durs.append(w.getnframes() / w.getframerate())
    snr_pilot.STIM = STIM
    hp = snr_pilot.headphone_check(np.random.default_rng(PLAN_SEED + 1))
    cond = dict(design="sft_calib", version=3, built="2026-12-09", plan_seed=PLAN_SEED, snr_db=snr,
                n_warmup=N_WARMUP_ONLINE, n_warmup_lab=K["N_WARMUP"], n_per_level=N_PER_LEVEL_ONLINE, n_per_level_lab=K["N_PER_LEVEL"], levels=dict(colour=list(LEVELS_COLOUR), audio=list(LEVELS_AUDIO)),
                timing_ms=dict(fix=300, colour=1000, sound=1000, probe=1000, window=int(K["RESP_WINDOW"] * 1000), feedback=800),
                rt_min_s=K["RT_MIN"], rt_max_s=K["RT_MAX"], trials=rows,
                dfp=dict(levels=dfp_levels, n_practice_sets=N_DFP_PRACTICE_SETS, n_sets=N_DFP_SETS, probes_per_set=K["PROBES_PER_SET"],
                         conditions={str(k): v[0] for k, v in K["COND"].items()}, sets=dfp_sets),
                headphone_check=hp)
    with open(os.path.join(OUT, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump(cond, f, indent=1)
    for dim in ("colour", "audio"):
        c = [r for r in rows if r["dim"] == dim and r["phase"] == "calib"]
        lv = sorted({r["x_planned"] for r in c if r["other"] == "T" and not r["is_match"]})
        print(f"{dim}: {sum(r['phase'] == 'warmup' for r in rows if r['dim'] == dim)} warm-up + {len(c)} calibration trials "
              f"({sum(r['other'] == 'T' and not r['is_match'] for r in c)} at levels {lv}, {sum(r['is_match'] and r['other'] == 'T' for r in c)} matches, "
              f"{sum(r['other'] != 'T' for r in c)} fillers)")
    mb = sum(os.path.getsize(os.path.join(STIM, x)) for x in os.listdir(STIM)) / 1e6
    cells = {}
    for st in dfp_sets:
        for q in st["probes"]:
            cells[q["cond_name"]] = cells.get(q["cond_name"], 0) + (st["block"] == 1)
    print(f"double-factorial part: {N_DFP_PRACTICE_SETS} practice set(s) + {N_DFP_SETS} sets x {K['PROBES_PER_SET']} probes at dE H/L {dfp_levels['de_h']:g}/{dfp_levels['de_l']:g}, "
          f"d' H/L {dfp_levels['dp_h']:g}/{dfp_levels['dp_l']:g}; probes per pairing in the {N_DFP_SETS} sets: {cells}; {18 * len(dfp_sets)} files")
    print(f"{len(rows)} trials, {3 * len(rows)} syllable files + {sum(len(t['files']) for t in hp)} headphone tones at {snr:+g} dB, "
          f"{mb:.1f} MB in {STIM}; syllable files {min(durs):.2f}-{max(durs):.2f} s")


if __name__ == "__main__":
    main()
