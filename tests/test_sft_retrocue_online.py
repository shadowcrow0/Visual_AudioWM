"""online/sft_retrocue/: the online SFT experiment with a retro-cue before every probe of part 3 (the lab program is
SFT_WM_retrocue_EN.py). What is checked here, without a browser:

  * the plan: parts 1 and 2 and the sets of part 3 are those of online/sft_main/ (the calibration bundles byte for
    byte); what is added per set and per probe is what the LAB program's own rule functions give (they are cut out of
    SFT_WM_retrocue_EN.py and run with the generator's seed); the cue types per condition; no cue mixes two pairs;
  * the sounds in the bundles: a studied sound and a probe in their pair's noise kind, the cue noises the bytes the lab
    program writes;
  * the manifest, the copied page files, the page program's own parts;
  * the converter: the lab's columns plus the cue columns, "retrocue" in every file name, a file of another plan or of
    the projects without a cue refused.
The page itself is run in a browser by tests/test_sft_retrocue_browser.py.
"""
import base64
import collections
import csv
import hashlib
import json
import os
import sys
import textwrap

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "online"))
import check_pavlovia_deploy as D  # noqa: E402
import make_sft_retrocue_stimuli as G2  # noqa: E402
import pavlovia_to_sft_calib_csv as C  # noqa: E402
import pavlovia_to_sft_retrocue_csv as X  # noqa: E402
import sft_noise  # noqa: E402

HERE = os.path.join(ROOT, "online", "sft_retrocue")
PLAN = json.load(open(os.path.join(HERE, "conditions.json"), encoding="utf-8"))
MAIN = json.load(open(os.path.join(ROOT, "online", "sft_main", "conditions.json"), encoding="utf-8"))
LAB = open(os.path.join(ROOT, "SFT_WM_retrocue_EN.py"), encoding="utf-8").read()
PAGE = open(os.path.join(HERE, "experiment.js"), encoding="utf-8").read()
SETS = PLAN["dfp"]["sets"]
RC = PLAN["retrocue"]
SET_ADDS = {"shape1", "shape2", "kind1", "kind2"}
PROBE_ADDS = {"probed_pair", "cue_type", "cue_pair", "cue_shape", "cue_kind", "probe_shape", "probe_kind", "snd_seed_cue", "cue_file"}


@pytest.fixture(scope="module")
def bundles():
    out = {}
    for f in sorted(os.listdir(os.path.join(HERE, "bundles"))):
        if f.startswith("stim_"):
            out.update(json.load(open(os.path.join(HERE, "bundles", f), encoding="utf-8")))
    return {k: base64.b64decode(v) for k, v in out.items()}


def test_the_plan_names_the_design_and_carries_the_lab_programs_cue_constants():
    lab = G2.read_constants(os.path.join(ROOT, "SFT_WM_retrocue_EN.py"), G2.RETRO_WANTED)
    assert (PLAN["design"], PLAN["procedure"], PLAN["version"]) == ("sft_retrocue", "retro_cue", 1)
    assert RC == dict(seed=G2.RETRO_SEED, cue_dur_s=lab["CUE_DUR"], cue_mix=lab["CUE_MIX"], probe_form=lab["PROBE_FORM"], shapes=list(lab["SHAPES"]),
                      kinds=list(sft_noise.sa.NOISE_KINDS), cue_colour=lab["CUE_COLOUR"], cue_noise_sr=lab["CUE_NOISE_SR"], none_shows="fixation")
    assert (RC["cue_dur_s"], RC["cue_mix"], RC["probe_form"]) == (1.0, dict(valid=2, invalid=1, none=1), "as_studied")      # the defaults the program was built on
    assert PLAN["timing_ms"]["cue"] == 1000 and {k: v for k, v in PLAN["timing_ms"].items() if k != "cue"} == MAIN["timing_ms"]
    assert PLAN["prolific"] == dict(completion_code="")                      # never invented: empty until the researcher gives it
    G2.check_same_base()                                                     # the two lab programs agree on every constant the plan is built from


def test_the_calibration_is_that_of_sft_main():
    """Parts 1 and 2 are not changed: the same trials, the same fit settings, the same display and saving rules, and
    the seven calibration bundles are the files of online/sft_main/ byte for byte (so: steady noise, no cue)."""
    for k in ("trials", "fit", "levels", "levels_provisional", "display", "save", "snr_db", "plan_seed", "n_warmup", "n_per_level", "rt_min_s", "rt_max_s", "headphone_check"):
        assert PLAN[k] == MAIN[k], k
    for g in ["hp"] + [f"p{k}" for k in range(1, 7)]:
        a, b = (open(os.path.join(ROOT, "online", d, "bundles", f"stim_{g}.json"), "rb").read() for d in ("sft_main", "sft_retrocue"))
        assert a == b, g


def test_part_3_has_the_sets_of_sft_main_plus_the_cue():
    D3, M3 = PLAN["dfp"], MAIN["dfp"]
    assert {k: D3[k] for k in ("de_grid", "n_practice_sets", "n_sets", "probes_per_set", "conditions")} == {k: M3[k] for k in ("de_grid", "n_practice_sets", "n_sets", "probes_per_set", "conditions")}
    assert len(SETS) == len(M3["sets"]) == 5
    for st, mt in zip(SETS, M3["sets"]):
        assert set(st) - set(mt) == SET_ADDS
        assert {k: v for k, v in st.items() if k not in SET_ADDS | {"probes"}} == {k: v for k, v in mt.items() if k != "probes"}      # also the file names of the two studied sounds
        for q, mq in zip(st["probes"], mt["probes"]):
            assert set(q) - set(mq) == PROBE_ADDS and {k: v for k, v in q.items() if k not in PROBE_ADDS} == mq


def lab_rules(form, seed):
    """pair_features, next_cue_type, cue_for and probe_form as SFT_WM_retrocue_EN.py defines them, cut out of the file."""
    a = LAB.index("def pair_features():")
    ns = dict(rng=np.random.default_rng(seed), SHAPES=tuple(RC["shapes"]), NOISE_KINDS=sft_noise.sa.NOISE_KINDS, CUE_MIX=RC["cue_mix"], PROBE_FORM=form)
    exec(textwrap.dedent(LAB[a:LAB.index("def cue_sound(kind, *tag):", a)]), ns)
    return ns


def test_every_set_and_probe_is_what_the_lab_programs_rules_give():
    """The generator repeats the lab's four rule functions (it cannot import a program that opens a window). Here the
    lab's own are run with the generator's seed, over the sets in the plan's order, and must give the plan."""
    ns = lab_rules(RC["probe_form"], RC["seed"])
    block = None
    for st in SETS:
        if st["block"] != block:
            ns["CUE_DECKS"].clear()
            block = st["block"]
        assert {k: st[k] for k in SET_ADDS} == ns["pair_features"]()
        for q in st["probes"]:
            pair = 1 + q["condition"] % 2
            cue_type = ns["next_cue_type"](q["cond_name"])
            assert (q["probed_pair"], q["cue_type"]) == (pair, cue_type)
            assert (q["cue_pair"], q["cue_shape"], q["cue_kind"]) == ns["cue_for"](cue_type, pair, st)
            assert (q["probe_shape"], q["probe_kind"]) == ns["probe_form"](pair, st)


def test_cue_types_per_condition_and_no_cue_mixes_two_pairs():
    main = [(st, q) for st in SETS if st["block"] == 1 for q in st["probes"]]
    got = collections.Counter((q["cond_name"], q["cue_type"]) for _, q in main)
    per = dict(AA=(8, 4, 4), **{k: (4, 2, 2) for k in ("HA", "LA", "AH", "AL")}, **{k: (2, 1, 1) for k in ("HH", "LH", "HL", "LL")})
    assert {k: tuple(got[(k, t)] for t in ("valid", "invalid", "none")) for k in per} == per       # 4 sets: 2 : 1 : 1 in every condition
    for name in per:                                                                             # dealt from one deck per condition: every 4 in a row hold the mix
        seq = [q["cue_type"] for _, q in main if q["cond_name"] == name]
        assert all(collections.Counter(seq[i:i + 4]) == RC["cue_mix"] for i in range(0, len(seq), 4)), name
    for st in SETS:
        assert sorted((st["shape1"], st["shape2"])) == sorted(RC["shapes"]) and sorted((st["kind1"], st["kind2"])) == sorted(RC["kinds"])
        for q in st["probes"]:
            assert (q["col_key"][5], q["snd_key"][5]) == (str(q["probed_pair"]),) * 2             # the probe's colour and sound are of ONE pair
            if q["cue_type"] == "none":
                assert (q["cue_pair"], q["cue_shape"], q["cue_kind"], q["snd_seed_cue"], q["cue_file"]) == ("", "", "", "", "")
                continue
            assert q["cue_pair"] == (q["probed_pair"] if q["cue_type"] == "valid" else 3 - q["probed_pair"])
            assert (q["cue_shape"], q["cue_kind"]) == (st[f"shape{q['cue_pair']}"], st[f"kind{q['cue_pair']}"])
            assert q["snd_seed_cue"] == str(sft_noise.seed_for("cue", st["block"], st["set"], q["probe"]))
            assert len({q["snd_seed_cue"], q["snd_seed_probe"], st["snd_seed_s1"], st["snd_seed_s2"]}) == 4
    assert {q["probe_shape"] for st in SETS for q in st["probes"]} == set(RC["shapes"])           # as_studied: no diamond


def test_the_sounds_are_mixed_with_their_pairs_noise_kind(bundles, tmp_path):
    name = lambda f: os.path.basename(f)       # noqa: E731

    def mixed(src, seed, kind):
        p = tmp_path / "x.wav"
        sft_noise.rebuild(src, PLAN["snr_db"], int(seed), str(p), kind)
        return p.read_bytes()

    other = dict(steady="pulsing", pulsing="steady")
    n = 0
    for st in SETS:
        for i in (1, 2):                                                    # the two studied sounds: every set
            got = bundles[name(st[f"file_s{i}"])]
            assert got == mixed(st[f"audio{i}_target_file"], st[f"snd_seed_s{i}"], st[f"kind{i}"])
            assert got != mixed(st[f"audio{i}_target_file"], st[f"snd_seed_s{i}"], other[st[f"kind{i}"]])
        for q in st["probes"][:4]:                                          # probes: the first four of every set, every file of each
            i = q["probed_pair"]
            assert q["probe_kind"] == st[f"kind{i}"]
            files = {None: q["file"]} if q["snd_level"] == "A" else q["files"]
            tokens = {None: st[f"audio{i}_target_file"], **{foil: token for foil, _, token in st[f"audio{i}_foils"]}}
            for foil, f in files.items():
                assert bundles[name(f)] == mixed(tokens[foil], q["snd_seed_probe"], q["probe_kind"]), f
                n += 1
    assert n > 100
    listed = [f for files in PLAN["dfp"]["bundle_groups"].values() for f in files]
    used = []
    for st in SETS:
        used += [st["file_s1"], st["file_s2"]]
        for q in st["probes"]:
            used += ([q["file"]] if "file" in q else list(q["files"].values())) + ([q["cue_file"]] if q["cue_file"] else [])
    used = [name(f) for f in used]
    assert sorted(listed) == sorted(used) and set(used) <= set(bundles)     # every file the page can ask for is in a bundle, and nothing else is


def test_the_cue_noises_are_the_bytes_the_lab_program_writes(bundles, tmp_path):
    cued = [(st, q) for st in SETS for q in st["probes"] if q["cue_type"] != "none"]
    assert len(cued) == 60 == len(PLAN["dfp"]["bundle_groups"]["c1"])
    for k, (st, q) in enumerate(cued):
        p = tmp_path / f"{k}.wav"
        sft_noise.sa.write_wav(str(p), *sft_noise.noise_alone(q["cue_kind"], RC["cue_dur_s"], int(q["snd_seed_cue"]), sr=RC["cue_noise_sr"]))     # SFT_WM_retrocue_EN.py cue_sound
        assert bundles[os.path.basename(q["cue_file"])] == p.read_bytes()
    assert "sft_noise.sa.write_wav(path, *sft_noise.noise_alone(kind, CUE_DUR, seed, sr=CUE_NOISE_SR))" in LAB
    assert sum(len(bundles[f]) for f in PLAN["dfp"]["bundle_groups"]["c1"]) < 2.0e6          # 60 x 1 s x 16 kHz x 16 bit


def test_manifest_and_copied_page_files(monkeypatch):
    monkeypatch.setitem(D.EXTRA, "sft_retrocue", list(G2.EXTRA_UPLOADS))     # the entry online/check_pavlovia_deploy.py needs for this project
    assert D.check_local("sft_retrocue") == []
    assert len(D.upload_list("sft_retrocue")) == 25                          # 8 page files + the fit's 2 + hp + p1..p6 + d1..d7 + c1
    for rel in G2.PAGE_COPIES:                                               # copies of online/sft_calib/: edited there, never here
        a, b = (open(os.path.join(ROOT, "online", d, rel), "rb").read() for d in ("sft_calib", "sft_retrocue"))
        assert a == b, rel
    assert "experiment.js" not in G2.PAGE_COPIES
    assert hashlib.sha256(open(os.path.join(ROOT, "online", "sft_fit_wasm", "sft_fit.wasm"), "rb").read()).hexdigest() == PLAN["fit"]["wasm_sha256"]


def test_the_page_program_has_the_cue_and_keeps_what_the_sft_page_had():
    for needle in ('const SHAPE_CSS = { square: "", circle: "border-radius:50%;", diamond: "transform:rotate(45deg);" };',
                   'id="cue-shape"', "trial_duration: T.cue", "still(FIX, T.cue)", "d.cue_drawn = cueSeen.drawn; d.cue_ms = cueSeen.ms;",
                   "shape: q.probe_shape", "procedure: cond.procedure", 'RC.probe_form === "neutral"',
                   # what the SFT pages have since plan versions 5 and 6: the fit, void trials, uploads, Prolific
                   "const use = rows.filter(r => !r.void &&", "filterCustom(r => !!r.task)", 'command: "finish", participantId: PID',
                   'params.get("PROLIFIC_PID")', "https://app.prolific.com/submissions/complete?cc=", "stampRow(d, (scope && scope.void) || studyVoid)"):
        assert needle in PAGE, needle
    assert '["fix", "colour", "sound", "feedback"].forEach(k => { T[k] = T[k] / SPEED; });' in PAGE      # ?speed= does not shorten the cue or the probe
    text = PAGE[PAGE.index("const RETRO_TEXT = {"):PAGE.index("};", PAGE.index("const RETRO_TEXT = {"))]
    for words in ("square", "circle", "steady noise", "pulsing noise", "grey shape", "short noise", "usually, but not always", "Sometimes there is no grey shape", "diamond"):
        assert words in text, words
    assert all(f"RETRO_TEXT.{k}" in PAGE for k in ("study", "cue", "answer", "neutral"))


# ---- the converter ----
def raw_rows(plan, lv=dict(de_h=41.7, de_l=18.6, dp_h=3.3, dp_l=1.2)):
    """A data file as the page writes it, made from the plan: every calibration trial and every part-3 probe answered
    correctly, except the probes whose cue is `none` in the practice set (unanswered)."""
    head = dict(participant="P20990101_000000", design=plan["design"], order_seed="7", snr_db=plan["snr_db"], version=plan["version"])
    out = []
    for t in plan["trials"]:
        out.append(dict(head, task="sft_calib", phase=t["phase"], dim=t["dim"], trial=t["row"], row=t["row"], is_match=t["is_match"],
                        x_planned="null" if t["x_planned"] is None else t["x_planned"], x=t["x"], other=t["other"], probe_col=t["probe_col"],
                        snd_s1=t["snd_s1"], snd_s2=t["snd_s2"], probe_snd=t["probe_snd"], seed_s1=t["seed_s1"], seed_s2=t["seed_s2"], seed_probe=t["seed_probe"],
                        key="y" if t["answer_same"] else "n", rt=900, correct=1))
    for st in plan["dfp"]["sets"]:
        R = C.resolve_set(st, plan["dfp"]["de_grid"], lv)
        for k, q in enumerate(st["probes"], 1):
            i, miss = q["probed_pair"], st["block"] == 0 and q["cue_type"] == "none"
            row = dict(head, task="sft_dfp", block=st["block"], set=st["set"], probe=k, plan_probe=q["probe"], condition=q["condition"], cond_name=q["cond_name"],
                       col_level=q["col_level"], snd_level=q["snd_level"], targetCol=R[q["col_key"]], targetAud=R[q["snd_key"]],
                       probe_file=q["file"] if q["snd_level"] == "A" else q["files"][R[f"audio{i}_{q['snd_level']}_foil"]],
                       col_de=0 if q["col_level"] == "A" else R[f"color{i}_{q['col_level']}_de"], snd_dprime=0 if q["snd_level"] == "A" else R[f"audio{i}_{q['snd_level']}_dprime"],
                       snd_seed_probe=q["snd_seed_probe"], snd_seed_s1=st["snd_seed_s1"], snd_seed_s2=st["snd_seed_s2"],
                       dfp_de_h=lv["de_h"], dfp_de_l=lv["de_l"], dfp_dp_h=lv["dp_h"], dfp_dp_l=lv["dp_l"], levels_source="test",
                       key="null" if miss else ("y" if q["answer_same"] else "n"), rt="null" if miss else 1200, correct="null" if miss else 1,
                       procedure=plan["procedure"], cue_dur=plan["retrocue"]["cue_dur_s"], probe_form=plan["retrocue"]["probe_form"],
                       cue_drawn=q["cue_shape"] or "fixation", cue_ms=1001, void="", void_study=0,
                       **{kk: q[kk] for kk in PROBE_ADDS}, **{kk: st[kk] for kk in SET_ADDS})
            row.update({kk: R[kk] for kk in C.SET_KEYS})
            out.append(row)
    return out


def write_raw(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def test_converter_writes_the_labs_columns_plus_the_cue_under_retrocue_names(tmp_path, monkeypatch, capsys):
    src = tmp_path / "P20990101_000000_sft_retrocue.csv"
    write_raw(src, raw_rows(PLAN))
    monkeypatch.setattr(X, "ROOT", str(tmp_path))
    keep = (C.DESIGNS, C.HERE, C.ROOT)
    X.convert(str(src), "RT01")
    assert (C.DESIGNS, C.HERE, C.ROOT) == keep                               # the other converter's settings are put back
    assert sorted(os.listdir(tmp_path / "data")) == ["RT01_retrocue_calib_trials.csv", "RT01_retrocue_main_online.csv"]      # no fits in this file; nothing named _simple_
    cal = list(csv.DictReader(open(tmp_path / "data" / "RT01_retrocue_calib_trials.csv", encoding="utf-8")))
    assert list(cal[0]) == C.COLS and len(cal) == sum(t["phase"] == "calib" for t in PLAN["trials"])
    main = list(csv.DictReader(open(tmp_path / "data" / "RT01_retrocue_main_online.csv", encoding="utf-8")))
    assert list(main[0]) == C.MAIN_COLS + X.CUE_COLS and len(main) == 80
    assert X.LAB_CUE_COLS == ["procedure", "cue_type", "cue_pair", "cue_shape", "cue_kind", "cue_dur", "snd_seed_cue", "probed_pair", "probe_form", "probe_shape", "probe_kind",
                              "shape1", "shape2", "kind1", "kind2"]
    for name in X.LAB_CUE_COLS:                                              # each is a column the lab program writes
        assert f"{name}=" in LAB or f'"{name}"' in LAB or name in ("shape1", "shape2", "kind1", "kind2"), name
    assert {r["procedure"] for r in main} == {"retro_cue"} and {r["cue_dur"] for r in main} == {"1.0"} and {r["participant"] for r in main} == {"RT01"}
    plan = {(st["block"], st["set"], q["probe"]): (st, q) for st in SETS for q in st["probes"]}
    for r in main:
        st, q = plan[(int(r["block"]), int(r["set"]), int(r["plan_probe"]))]
        assert (r["cue_type"], r["cue_pair"], r["cue_shape"], r["cue_kind"], r["snd_seed_cue"], r["cue_file"]) == (q["cue_type"], str(q["cue_pair"]), q["cue_shape"], q["cue_kind"], q["snd_seed_cue"], q["cue_file"])
        assert (r["probed_pair"], r["probe_shape"], r["probe_kind"], r["shape1"], r["kind2"]) == (str(q["probed_pair"]), q["probe_shape"], q["probe_kind"], st["shape1"], st["kind2"])
        assert r["cue_drawn"] == (q["cue_shape"] or "fixation") and r["cue_ms"] == "1001"
        assert (r["ResponseBox.keys"] == "") == (r["block"] == "0" and r["cue_type"] == "none")
    said = capsys.readouterr().out
    assert "RT01_retrocue_calib_trials.csv" in said and "RT01_retrocue_main_online.csv" in said and "_simple_" not in said
    assert "valid     32 probes, correct 32/32 answered" in said and "invalid   16 probes" in said and "none      16 probes" in said and "80/80 probes showed what the plan says" in said
    # the same content may be written again; other content is refused without --force
    X.convert(str(src), "RT01")
    rows = raw_rows(PLAN)
    rows[-1]["key"], rows[-1]["correct"] = "y", 0
    other = tmp_path / "other_answers.csv"
    write_raw(other, rows)
    with pytest.raises(SystemExit, match="already exists with different content"):
        X.convert(str(other), "RT01")
    X.convert(str(other), "RT01", force=True)


def test_converter_refuses_a_file_that_is_not_this_plans(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "ROOT", str(tmp_path))
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    rows = raw_rows(PLAN)
    first = next(k for k, r in enumerate(rows) if r["task"] == "sft_dfp" and r["cue_type"] == "valid")
    for n, change in enumerate((dict(cue_type="invalid"), dict(cue_shape="diamond"), dict(probe_kind="steady" if rows[first]["probe_kind"] == "pulsing" else "pulsing"),
                                dict(probe_form="neutral"), dict(snd_seed_cue="12345"))):
        bad = [dict(r) for r in rows]
        bad[first].update(change)
        p = tmp_path / f"bad{n}.csv"
        write_raw(p, bad)
        with pytest.raises(SystemExit, match="cue columns of 1 part-3 probes do not match"):
            X.convert(str(p), f"BAD{n}")
    # the stimuli themselves are checked by the converter of the SFT pages (another sound than the plan gives)
    bad = [dict(r) for r in rows]
    bad[first]["targetAud"] = "stimuli/T01_zz3.wav"
    p = tmp_path / "bad_stim.csv"
    write_raw(p, bad)
    with pytest.raises(SystemExit, match="do not match"):
        X.convert(str(p), "BAD9")
    # the two converters do not read each other's files
    src = tmp_path / "retro.csv"
    write_raw(src, rows)
    with pytest.raises(SystemExit, match="not one of"):
        C.convert(str(src), "BAD10")
    nocue = [dict(r, design="sft_main") for r in rows]
    p = tmp_path / "sft_main.csv"
    write_raw(p, nocue)
    with pytest.raises(SystemExit, match="not 'sft_retrocue'"):
        X.convert(str(p), "BAD11")
    assert not os.path.exists(tmp_path / "data") or not [f for f in os.listdir(tmp_path / "data") if f.startswith("BAD")]      # nothing was written for a refused file


def test_the_other_probe_form_builds_a_plan_with_diamonds_and_steady_probes(tmp_path):
    """PROBE_FORM 'neutral' (the generator's --probe-form): the same sets, cues and seeds; every probe is a diamond in
    steady noise, so a probe file is the one sft_main plays wherever sft_main's set is the same."""
    plan = G2.build(out=str(tmp_path / "sft_retrocue"), probe_form="neutral", quiet=True)
    assert plan["retrocue"]["probe_form"] == "neutral" and not os.path.exists(tmp_path / "sft_retrocue" / "MANIFEST.sha256")
    for st, base in zip(plan["dfp"]["sets"], SETS):
        assert {k: st[k] for k in SET_ADDS} == {k: base[k] for k in SET_ADDS}
        for q, b in zip(st["probes"], base["probes"]):
            assert (q["probe_shape"], q["probe_kind"]) == ("diamond", "steady")
            assert {k: v for k, v in q.items() if k not in ("probe_shape", "probe_kind")} == {k: v for k, v in b.items() if k not in ("probe_shape", "probe_kind")}
    new = json.load(open(tmp_path / "sft_retrocue" / "bundles" / "stim_d1.json", encoding="utf-8"))
    old = json.load(open(os.path.join(ROOT, "online", "sft_main", "bundles", "stim_d1.json"), encoding="utf-8"))
    st = plan["dfp"]["sets"][0]
    probe_files = [os.path.basename(f) for q in st["probes"] for f in ([q["file"]] if "file" in q else q["files"].values())]
    assert len(probe_files) > 50 and all(new[f] == old[f] for f in probe_files if f in new)      # steady probes = the files of the experiment without a cue
    pulsing = next(i for i in (1, 2) if st[f"kind{i}"] == "pulsing")
    assert new[f"d_b0_s01_s{pulsing}.wav"] != old[f"d_b0_s01_s{pulsing}.wav"]                     # the studied sound of the pulsing pair is not
    assert open(tmp_path / "sft_retrocue" / "experiment.js", "rb").read() == open(os.path.join(HERE, "experiment.js"), "rb").read()
    # the converter reads a file of that build with --plan, and refuses it against the default plan
    src = tmp_path / "neutral.csv"
    write_raw(src, raw_rows(plan))
    keep = X.ROOT
    try:
        X.ROOT = str(tmp_path)
        X.convert(str(src), "NT01", plan_dir=str(tmp_path / "sft_retrocue"))
        main = list(csv.DictReader(open(tmp_path / "data" / "NT01_retrocue_main_online.csv", encoding="utf-8")))
        assert {(r["probe_form"], r["probe_shape"], r["probe_kind"]) for r in main} == {("neutral", "diamond", "steady")}
        with pytest.raises(SystemExit, match="do not match"):
            X.convert(str(src), "NT02")
    finally:
        X.ROOT = keep
