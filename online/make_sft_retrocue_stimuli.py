"""Build online/sft_retrocue/: the online SFT experiment WITH A RETRO-CUE before every probe of part 3 (2026-12-31).
The lab program is SFT_WM_retrocue_EN.py. online/sft_calib/ and online/sft_main/ are not touched by this script and
stay the projects without a cue.

    python online/make_sft_retrocue_stimuli.py
        writes online/sft_retrocue/: stim/*.wav, conditions.json, bundles/, the copied page files, MANIFEST.sha256
    python online/make_sft_retrocue_stimuli.py --out <folder> --probe-form neutral
        the same project built somewhere else with the other probe form (the tests do this; no manifest is written)

What is taken from online/make_sft_calib_stimuli.py, by calling its functions with its seeds, so that it is THE SAME:
  * parts 1 and 2 (the two calibrations): the plan, every file, the fit. No cue, squares, steady noise. The seven
    calibration bundles (hp, p1..p6) come out byte for byte those of online/sft_main/ (tests/test_sft_retrocue_online.py);
  * part 3's sets: the studied colours and sounds, the 16 probes of each set, the tables a participant's levels select
    from, the noise seeds, the number of sets (1 practice set + 4 sets).
What this script adds to part 3 (the rules are the lab program's, read from SFT_WM_retrocue_EN.py: CUE_DUR, CUE_MIX,
PROBE_FORM, SHAPES, CUE_COLOUR, CUE_NOISE_SR):
  * per set, two independent random draws: which pair's colour is a square and which a circle (shape1 / shape2), which
    pair's sound is in steady and which in pulsing noise (kind1 / kind2). The two studied sounds are mixed accordingly;
  * per probe: the cue type, dealt valid : invalid : none = CUE_MIX from one shuffled deck per condition name (the decks
    are emptied between the practice set and the sets, as in the lab), and from it the cue's pair, shape and noise kind;
    a file of noise alone for every cued probe (sft_noise.noise_alone, seed_for("cue", block, set, probe): the bytes
    the lab program writes for that probe);
  * the probe's own form (PROBE_FORM): its shape, and the noise kind its sound files are mixed with.
One plan for everybody, as in the other online SFT projects: the shapes, the noise kinds and the cue type of every
probe are the plan's; what the browser shuffles per participant is the ORDER of a set's 16 probes.

The page program online/sft_retrocue/experiment.js is this project's own source (it started as a copy of
online/sft_calib/experiment.js). index.html, the jsPsych files and the fit's two files are copied from
online/sft_calib/ every time this script runs: edit them there.

The bundles are packed here (the same layout as online/pack_stimuli.py writes for sft_main, plus one bundle for the cue
noises), and the manifest is written here, so one command builds everything that is uploaded.
"""
import ast
import base64
import hashlib
import json
import os
import shutil
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import make_sft_calib_stimuli as G  # noqa: E402   (the calibration plan, the sets of part 3, the lab constants; it changes to the repository root)
import check_pavlovia_deploy as D  # noqa: E402
import sft_noise  # noqa: E402

NAME = "sft_retrocue"
OUT = os.path.join(HERE, NAME)
LAB_SCRIPT = os.path.join(ROOT, "SFT_WM_retrocue_EN.py")
RETRO_WANTED = ("PROCEDURE", "CUE_DUR", "CUE_MIX", "PROBE_FORM", "SHAPES", "CUE_COLOUR", "CUE_NOISE_SR")
VERSION = 1                     # of THIS project's plan (sft_main's own version number is not this one)
BUILT = "2026-12-31"
RETRO_SEED = G.PLAN_SEED + 3    # its own generator: the calibration plan and the sets stay those of sft_main whatever is drawn here
MINUTES = 30                    # what the welcome page says. The value of sft_main; the cue adds 80 s to a whole session. Not measured.
PROLIFIC_COMPLETION_CODE = ""   # the completion code of the Prolific study that points at this project ("" = none yet; never invented)
PAGE_COPIES = [f for f in G.PAGE_FILES if f != "experiment.js"] + ["js/sft_fit.js", "js/sft_fit_wasm.js"]   # copied from online/sft_calib/
EXTRA_UPLOADS = ["js/sft_fit.js", "js/sft_fit_wasm.js"]     # what check_pavlovia_deploy.EXTRA has to list for this project


def read_constants(path, wanted):
    """Header constants of a lab script, read from the file (first assignment of each name), as
    make_sft_calib_stimuli.lab_constants does; dict(...) of plain values is allowed."""
    out = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if not isinstance(node, ast.Assign):
            continue
        tgt = node.targets[0]
        names = [tgt.id] if isinstance(tgt, ast.Name) else [e.id for e in getattr(tgt, "elts", []) if isinstance(e, ast.Name)]
        if not any(n in wanted for n in names):
            continue
        val = eval(compile(ast.Expression(node.value), path, "eval"), {"__builtins__": {}, "dict": dict})
        for n, v in zip(names, val if len(names) > 1 else [val]):
            if n in wanted and n not in out:
                out[n] = v
    missing = [n for n in wanted if n not in out]
    if missing:
        raise SystemExit(f"{path}: could not read {missing}")
    return out


R = read_constants(LAB_SCRIPT, RETRO_WANTED)
KINDS = tuple(sft_noise.sa.NOISE_KINDS)


def check_same_base():
    """The retro-cue lab program is a copy of SFT_WM_nochange_EN.py: every constant the online plan is built from must
    still have the same value in both, or this project would silently follow the wrong one."""
    mine = read_constants(LAB_SCRIPT, G.WANTED)
    diff = [n for n in G.WANTED if mine[n] != G.K[n]]
    if diff:
        raise SystemExit(f"SFT_WM_retrocue_EN.py and SFT_WM_nochange_EN.py differ in {diff}: the online plan is built from the latter's values")


# ---- the rules of SFT_WM_retrocue_EN.py (pair_features, next_cue_type, cue_for, probe_form), with a generator of their own ----
def pair_features(rng):
    a, b = int(rng.integers(2)), int(rng.integers(2))
    return dict(shape1=R["SHAPES"][a], shape2=R["SHAPES"][1 - a], kind1=KINDS[b], kind2=KINDS[1 - b])


def next_cue_type(decks, cond_name, rng):
    deck = decks.setdefault(cond_name, [])
    if not deck:
        deck.extend(t for t, n in R["CUE_MIX"].items() for _ in range(n))
        rng.shuffle(deck)
    return deck.pop()


def cue_for(cue_type, probed_pair, st):
    if cue_type == "none":
        return "", "", ""
    pair = probed_pair if cue_type == "valid" else 3 - probed_pair
    return pair, st[f"shape{pair}"], st[f"kind{pair}"]


def probe_form_of(form, probed_pair, st):
    if form == "as_studied":
        return st[f"shape{probed_pair}"], st[f"kind{probed_pair}"]
    return "diamond", "steady"


def add_retrocue(sets, rng, form):
    """Give every set its shapes and noise kinds and every probe its cue and its own form (in place). The probes are
    taken in the plan's order; the decks are emptied where the practice ends, as in the lab (CUE_DECKS.clear())."""
    decks, block = {}, None
    for st in sets:
        if st["block"] != block:
            decks, block = {}, st["block"]
        st.update(pair_features(rng))
        for q in st["probes"]:
            pair = 1 + q["condition"] % 2                       # COND: even numbers show colour1 / audio1 stimuli, odd ones colour2 / audio2
            if (q["col_key"][5], q["snd_key"][5]) != (str(pair), str(pair)):
                raise SystemExit(f"probe {q['probe']} of set {st['block']}/{st['set']}: condition {q['condition']} does not show pair {pair}")
            cue_type = next_cue_type(decks, q["cond_name"], rng)
            cue_pair, cue_shape, cue_kind = cue_for(cue_type, pair, st)
            shape, kind = probe_form_of(form, pair, st)
            q.update(probed_pair=pair, cue_type=cue_type, cue_pair=cue_pair, cue_shape=cue_shape, cue_kind=cue_kind, probe_shape=shape, probe_kind=kind,
                     snd_seed_cue="" if cue_type == "none" else str(sft_noise.seed_for("cue", st["block"], st["set"], q["probe"])))   # a string: a browser rounds 64-bit integers


def pack(out, plan):
    """stim/*.wav -> bundles/stim_<group>.json (file name -> base64) and bundles/index.json: what online/pack_stimuli.py
    writes for sft_main (hp; p1..p6 = the calibration trials in six parts; the groups the plan names for part 3)."""
    stim, dst = os.path.join(out, "stim"), os.path.join(out, "bundles")
    os.makedirs(dst, exist_ok=True)
    groups = {"hp": [f for t in plan["headphone_check"] for f in t["files"]]}
    per = -(-len(plan["trials"]) // 6)
    for k in range(6):
        groups[f"p{k + 1}"] = [os.path.basename(t[f"file_{slot}"]) for t in plan["trials"][k * per:(k + 1) * per] for slot in ("s1", "s2", "probe")]
    groups.update({g: list(files) for g, files in plan["dfp"]["bundle_groups"].items()})
    for f in os.listdir(dst):                        # a rebuild must not leave bundles of an older plan behind (they would be uploaded)
        if f.startswith("stim_") and f.endswith(".json") and f[5:-5] not in groups:
            os.remove(os.path.join(dst, f))
    index = {}
    for g, files in groups.items():
        data = {f: base64.b64encode(open(os.path.join(stim, f), "rb").read()).decode("ascii") for f in files}
        path = os.path.join(dst, f"stim_{g}.json")
        json.dump(data, open(path, "w"), separators=(",", ":"))
        index[g] = dict(file=f"bundles/stim_{g}.json", n=len(files), mb=round(os.path.getsize(path) / 1e6, 2))
    json.dump(index, open(os.path.join(dst, "index.json"), "w"), indent=1)
    return index


def build(out=OUT, probe_form=None, quiet=False):
    form = probe_form or R["PROBE_FORM"]
    if form not in ("as_studied", "neutral"):
        raise SystemExit(f"probe form {form!r}: use 'as_studied' or 'neutral'")
    check_same_base()
    if (sft_noise.NOISE_LEAD_MS, sft_noise.NOISE_TAIL_MS) != (150.0, 100.0):
        raise SystemExit("sft_noise lead / tail are not the experiment's 150 / 100 ms: something imported in this process changed them")
    snr = G.K["SND_SNR_DB"]
    if snr is None:
        raise SystemExit("SND_SNR_DB is None in the lab script: the online version pre-mixes noise and needs a value")
    if PROLIFIC_COMPLETION_CODE and not PROLIFIC_COMPLETION_CODE.isalnum():
        raise SystemExit(f"PROLIFIC_COMPLETION_CODE {PROLIFIC_COMPLETION_CODE!r}: a Prolific completion code is letters and digits only")
    stim = os.path.join(out, "stim")
    os.makedirs(stim, exist_ok=True)
    for f in os.listdir(stim):                       # a rebuild must not leave files of an older plan behind (they would be packed)
        os.remove(os.path.join(stim, f))
    durs = []

    def mix(src, seed, fn, kind="steady"):
        sft_noise.rebuild(src, snr, int(seed), os.path.join(stim, fn), kind)
        with wave.open(os.path.join(stim, fn)) as w:
            durs.append(w.getnframes() / w.getframerate())
        return "stim/" + fn

    # ---- parts 1 and 2: the calibration of sft_main (same generator seed, same order of draws), steady noise ----
    rng = np.random.default_rng(G.PLAN_SEED)
    rows = G.dim_plan(rng, "colour") + G.dim_plan(rng, "audio")
    for r in rows:
        for slot in ("s1", "s2", "probe"):
            r[f"file_{slot}"] = mix(r["probe_snd"] if slot == "probe" else r[f"snd_{slot}"], r[f"seed_{slot}"], f"{r['phase'][0]}_{r['dim']}_{r['row']:02d}_{slot}.wav")
    # ---- part 3: the sets of sft_main, then the retro-cue ----
    dfp_levels, sets = G.dfp_plan(np.random.default_rng(G.DFP_SEED))
    G.check_resolve(sets)
    add_retrocue(sets, np.random.default_rng(RETRO_SEED), form)
    dfp_files, cue_files = [], []
    for st in sets:
        base = f"d_b{st['block']}_s{st['set']:02d}"
        for i in (1, 2):                                          # each studied sound in its pair's noise kind
            st[f"file_s{i}"] = mix(st[f"audio{i}_target_file"], st[f"snd_seed_s{i}"], f"{base}_s{i}.wav", st[f"kind{i}"])
            dfp_files.append(f"{base}_s{i}.wav")
        for q in st["probes"]:
            i, kind = q["probed_pair"], q["probe_kind"]
            if q["snd_level"] == "A":
                q["file"] = mix(st[f"audio{i}_target_file"], q["snd_seed_probe"], f"{base}_p{q['probe']:02d}.wav", kind)
                dfp_files.append(os.path.basename(q["file"]))
            else:                                                 # one file per consonant the participant's level can select, all with this probe's noise
                q["files"] = {foil: mix(token, q["snd_seed_probe"], f"{base}_p{q['probe']:02d}_{foil}.wav", kind) for foil, _, token in st[f"audio{i}_foils"]}
                dfp_files += [os.path.basename(f) for f in q["files"].values()]
            if q["cue_type"] != "none":                           # the cue: noise alone, the bytes SFT_WM_retrocue_EN.py's cue_sound writes
                fn = f"{base}_c{q['probe']:02d}.wav"
                sft_noise.sa.write_wav(os.path.join(stim, fn), *sft_noise.noise_alone(q["cue_kind"], R["CUE_DUR"], int(q["snd_seed_cue"]), sr=R["CUE_NOISE_SR"]))
                q["cue_file"] = "stim/" + fn
                cue_files.append(fn)
            else:
                q["cue_file"] = ""
    n = G.DFP_FILES_PER_BUNDLE
    groups = {f"d{k // n + 1}": dfp_files[k:k + n] for k in range(0, len(dfp_files), n)}
    groups.update({f"c{k // n + 1}": cue_files[k:k + n] for k in range(0, len(cue_files), n)})
    # ---- the page files: copied from online/sft_calib/ (index.html, jsPsych, the fit); experiment.js is this project's own ----
    wasm_sha = hashlib.sha256(open(os.path.join(HERE, "sft_fit_wasm", "sft_fit.wasm"), "rb").read()).hexdigest()
    if wasm_sha not in open(os.path.join(G.OUT_CALIB, "js", "sft_fit_wasm.js"), encoding="utf-8").read():
        raise SystemExit("online/sft_calib/js/sft_fit_wasm.js does not carry online/sft_fit_wasm/sft_fit.wasm: run python online/make_sft_calib_stimuli.py first")
    os.makedirs(os.path.join(out, "js"), exist_ok=True)
    for rel in PAGE_COPIES:
        shutil.copyfile(os.path.join(G.OUT_CALIB, rel), os.path.join(out, rel))
    if os.path.abspath(out) != os.path.abspath(OUT):
        shutil.copyfile(os.path.join(OUT, "experiment.js"), os.path.join(out, "experiment.js"))
    kw = G.fit_sft_calib.lab_header()["FIT_KW"]
    fit = dict(tune=kw["tune"], draws=kw["draws"], chains=kw["chains"], target_accept=kw["target_accept"], plateau=G.CALIB_PLATEAU, seed=42, wasm_sha256=wasm_sha)
    keep = G.snr_pilot.STIM                               # the headphone tones' generator writes into its module's folder: point it here, then put it back
    try:
        G.snr_pilot.STIM = stim
        hp = G.snr_pilot.headphone_check(np.random.default_rng(G.PLAN_SEED + 1))
    finally:
        G.snr_pilot.STIM = keep
    cue_ms = int(round(R["CUE_DUR"] * 1000))
    plan = dict(design=NAME, procedure=R["PROCEDURE"], minutes=MINUTES, prolific=dict(completion_code=PROLIFIC_COMPLETION_CODE),
                version=VERSION, built=BUILT, plan_seed=G.PLAN_SEED, snr_db=snr,
                display=dict(require_fullscreen=G.REQUIRE_FULLSCREEN, zoom_tolerance=G.ZOOM_TOLERANCE, poll_ms=G.GUARD_POLL_MS), save=dict(every_trial=G.SAVE_EVERY_TRIAL),
                n_warmup=G.N_WARMUP_ONLINE, n_warmup_lab=G.K["N_WARMUP"], n_per_level=G.N_PER_LEVEL_ONLINE, n_per_level_lab=G.K["N_PER_LEVEL"],
                levels=dict(colour=list(G.LEVELS_COLOUR), audio=list(G.LEVELS_AUDIO)),
                timing_ms=dict(fix=300, colour=1000, sound=1000, cue=cue_ms, probe=1000, window=int(G.K["RESP_WINDOW"] * 1000), feedback=800),
                rt_min_s=G.K["RT_MIN"], rt_max_s=G.K["RT_MAX"], trials=rows, fit=fit, levels_provisional=dfp_levels,
                retrocue=dict(seed=RETRO_SEED, cue_dur_s=R["CUE_DUR"], cue_mix=R["CUE_MIX"], probe_form=form, shapes=list(R["SHAPES"]), kinds=list(KINDS),
                              cue_colour=R["CUE_COLOUR"], cue_noise_sr=R["CUE_NOISE_SR"], none_shows="fixation"),
                dfp=dict(de_grid=G.de_grid(), n_practice_sets=G.N_DFP_PRACTICE_SETS, n_sets=G.N_DFP_SETS, probes_per_set=G.K["PROBES_PER_SET"],
                         conditions={str(k): v[0] for k, v in G.K["COND"].items()}, bundle_groups=groups, sets=sets),
                headphone_check=hp)
    with open(os.path.join(out, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    index = pack(out, plan)
    if os.path.abspath(out) == os.path.abspath(OUT):
        D.EXTRA.setdefault(NAME, list(EXTRA_UPLOADS))         # in this process only; the entry belongs in check_pavlovia_deploy.py
        D.write_manifest(NAME)
    if not quiet:
        main_sets = [st for st in sets if st["block"] == 1]
        counts = {}
        for st in main_sets:
            for q in st["probes"]:
                c = counts.setdefault(q["cond_name"], dict(valid=0, invalid=0, none=0))
                c[q["cue_type"]] += 1
        size = lambda names: sum(os.path.getsize(os.path.join(stim, x)) for x in names) / 1e6          # noqa: E731
        print(f"calibration: {len(rows)} trials, {3 * len(rows)} files, as online/sft_main (steady noise, no cue)")
        print(f"part 3: {G.N_DFP_PRACTICE_SETS} practice set(s) + {G.N_DFP_SETS} sets x {G.K['PROBES_PER_SET']} probes; probe form {form!r}; cue {R['CUE_DUR']:g} s, "
              f"valid : invalid : none = {R['CUE_MIX']}")
        print("  shapes and noise kinds per set (block/set: pair 1 | pair 2): "
              + "; ".join(f"{st['block']}/{st['set']}: {st['shape1']}+{st['kind1']} | {st['shape2']}+{st['kind2']}" for st in sets))
        print("  cue types per condition in the sets without feedback (valid/invalid/none): " + "  ".join(f"{k} {v['valid']}/{v['invalid']}/{v['none']}" for k, v in sorted(counts.items())))
        print(f"  {len(dfp_files)} syllable files ({size(dfp_files):.1f} MB), {len(cue_files)} cue noises of {R['CUE_DUR']:g} s at {R['CUE_NOISE_SR']} Hz ({size(cue_files):.2f} MB); "
              f"syllable files {min(durs):.2f}-{max(durs):.2f} s")
        print(f"bundles: {len(index)} files, {sum(v['mb'] for v in index.values()):.1f} MB ("
              + ", ".join(f"{g} {v['mb']:g}" for g, v in index.items()) + ")")
    return plan


if __name__ == "__main__":
    arg = lambda name: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None      # noqa: E731
    build(out=os.path.abspath(arg("--out")) if arg("--out") else OUT, probe_form=arg("--probe-form"))
