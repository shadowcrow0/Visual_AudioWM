"""online/sft_calib/ and online/sft_main/: the online plan is the lab's calibration (same counts, levels, seeds), and its data convert to the lab's format.

Two projects since 2026-12-17 (DECISIONS 42): sft_calib is the adaptive procedure only, sft_main the same calibration
followed by the main task (part 3). One page program and one calibration plan; only sft_main's plan has `dfp`.

Since plan version 5 the page fits the calibration model itself and builds part 3 from the participant's own levels:
the tests of part 3 check the tables the plan carries for that and the rule that picks from them; the page itself is run
in a browser by tests/test_sft_calib_browser.py."""
import csv
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "online"))
import check_pavlovia_deploy as D  # noqa: E402
import pavlovia_to_sft_calib_csv as C  # noqa: E402
import sft_noise  # noqa: E402
from adaptive_vawm_EN import LEVELS_AUDIO, LEVELS_COLOUR  # noqa: E402

COND = json.load(open(os.path.join(ROOT, "online", "sft_calib", "conditions.json"), encoding="utf-8"))      # the adaptive procedure only
MAIN = json.load(open(os.path.join(ROOT, "online", "sft_main", "conditions.json"), encoding="utf-8"))       # the whole experiment
T = COND["trials"]


def lab(name):
    """A header constant of the lab script, read the way the generator reads it."""
    import make_sft_calib_stimuli as G
    return G.K[name]


def test_plan_has_the_labs_structure():
    for dim, levels in (("colour", LEVELS_COLOUR), ("audio", LEVELS_AUDIO)):
        cal = [t for t in T if t["dim"] == dim and t["phase"] == "calib"]
        diff = [t for t in cal if t["other"] == "T" and not t["is_match"]]
        assert sorted({t["x_planned"] for t in diff}) == sorted(float(v) for v in levels)
        assert all(sum(t["x_planned"] == lv for t in diff) == COND["n_per_level"] for lv in levels)      # online: 8 per level, lab: 5 (generator docstring)
        n_match = sum(t["other"] == "T" and t["is_match"] for t in cal)
        assert abs(n_match / (n_match + len(diff)) - lab("P_MATCH")) < 0.01
        assert sum(t["other"] != "T" for t in cal) == lab("N_FILLER")
        assert sum(t["dim"] == dim and t["phase"] == "warmup" for t in T) == COND["n_warmup"]
    assert COND["snr_db"] == lab("SND_SNR_DB") and COND["timing_ms"]["window"] == lab("RESP_WINDOW") * 1000


def test_seeds_are_the_labs_and_are_strings():
    for t in T:
        for slot in ("s1", "s2", "probe"):
            assert t[f"seed_{slot}"] == str(sft_noise.seed_for(t["phase"], t["dim"], t["row"], slot))


def test_probe_and_studied_item_never_share_a_noise_sample():
    assert all(len({t["seed_s1"], t["seed_s2"], t["seed_probe"]}) == 3 for t in T)


def test_manifest_matches_the_upload_files():
    assert D.check_local("sft_calib") == [] and D.check_local("sft_main") == []
    assert len(D.upload_list("sft_calib")) == 17                             # 8 page files + the fit's 2 + hp + p1..p6
    assert len(D.upload_list("sft_main")) == 24                              # the same + d1..d7 (part 3: a file for every foil a level can select)


def test_the_two_projects_are_one_program_and_one_calibration():
    """sft_calib = the adaptive procedure only, sft_main = the same followed by the main task. Everything they share is
    byte-identical (the generator copies it), and the plans differ in exactly: design, minutes, dfp."""
    import make_sft_calib_stimuli as G
    assert (COND["design"], MAIN["design"]) == ("sft_calib", "sft_main") and "dfp" not in COND and "dfp" in MAIN
    assert {k for k in set(COND) | set(MAIN) if COND.get(k) != MAIN.get(k)} - {"prolific"} == {"design", "minutes", "dfp"}      # prolific: each project has its own completion code
    shared = G.PAGE_FILES + ["js/sft_fit.js", "js/sft_fit_wasm.js", "bundles/stim_hp.json"] + [f"bundles/stim_p{k}.json" for k in range(1, 7)]
    for rel in shared:
        a, b = (open(os.path.join(ROOT, "online", d, rel), "rb").read() for d in ("sft_calib", "sft_main"))
        assert a == b, rel
    assert not [f for f in os.listdir(os.path.join(ROOT, "online", "sft_calib", "bundles")) if f.startswith("stim_d")]      # no main-task sounds in the calibration project
    page = open(os.path.join(ROOT, "online", "sft_calib", "experiment.js"), encoding="utf-8").read()
    assert "cond.dfp || null" in page and "cond.levels_provisional" in page    # the page runs part 3 only when the plan has one


def test_converter_writes_the_labs_columns(tmp_path, monkeypatch):
    src = tmp_path / "P20990101_000000_sft_calib.csv"
    keys = ["task", "participant", "design", "order_seed", "snr_db", "phase", "dim", "trial", "row", "is_match", "x_planned", "x", "other",
            "probe_col", "snd_s1", "snd_s2", "probe_snd", "seed_s1", "seed_s2", "seed_probe", "key", "rt", "correct"]
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for t in T:
            key = "y" if t["answer_same"] else "n"
            w.writerow(dict(task="sft_calib", participant="P20990101_000000", design="sft_calib", order_seed="7", snr_db=COND["snr_db"], phase=t["phase"],
                            dim=t["dim"], trial=t["row"], row=t["row"], is_match=t["is_match"], x_planned="null" if t["x_planned"] is None else t["x_planned"],
                            x=t["x"], other=t["other"], probe_col=t["probe_col"], snd_s1=t["snd_s1"], snd_s2=t["snd_s2"], probe_snd=t["probe_snd"], seed_s1=t["seed_s1"], seed_s2=t["seed_s2"],
                            seed_probe=t["seed_probe"], key=key if t["row"] != 5 else "null", rt=900 if t["row"] != 5 else "null", correct=1 if t["row"] != 5 else "null"))
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    dst = C.convert(str(src), "TEST01")
    rows = list(csv.DictReader(open(dst, encoding="utf-8")))
    assert list(rows[0]) == C.COLS and len(rows) == sum(t["phase"] == "calib" for t in T) and {r["dim"] for r in rows} == {"colour", "audio"}
    assert all(r["rt"] in ("", "0.9") for r in rows) and sum(r["key"] == "" for r in rows) == 2      # the two row-5 trials had no response
    # a session of another plan version (same seeds, one other probe file) must be refused, not converted silently
    text = src.read_text(encoding="utf-8")
    probe = next(t["probe_snd"] for t in T if t["dim"] == "audio" and not t["is_match"])
    other = tmp_path / "other_plan.csv"
    other.write_text(text.replace("," + probe + ",", ",stimuli/T01_zz3.wav,", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not match"):
        C.convert(str(other), "TEST02")


def test_a_different_probe_is_never_something_that_was_studied():
    """The keyed answer must be what a perfect memory would say: "same" exactly when the probe's colour and the probe's
    sound are both among the two studied colours and the two studied sounds. And a foil consonant is never one of the
    two studied consonants, whatever the talker (found 2026-12-08: 4 of the 204 trials had one; DECISIONS 35)."""
    cons = lambda p: os.path.basename(p).split("_")[1]                       # noqa: E731
    for t in COND["trials"]:
        both = t["probe_snd"] in (t["snd_s1"], t["snd_s2"]) and t["probe_col"] in (t["c1"], t["c2"])
        assert int(both) == t["answer_same"], (t["phase"], t["dim"], t["row"])
        if t["probe_snd"] not in (t["snd_s1"], t["snd_s2"]):
            assert cons(t["probe_snd"]) not in (cons(t["snd_s1"]), cons(t["snd_s2"])), (t["phase"], t["dim"], t["row"])
    assert COND["version"] == 6 and COND["snr_db"] == 0.0


def test_version_6_full_screen_zoom_uploads_and_prolific_are_in_the_plan_and_the_page():
    """Plan version 6 (DECISIONS 43): the SFT pages enforce full screen and 100 % zoom and send the data after every
    probe, with the settings of the online GRT page; a Prolific completion code is letters and digits or empty."""
    grt = json.load(open(os.path.join(ROOT, "online", "grt_calib", "conditions.json"), encoding="utf-8"))
    for plan in (COND, MAIN):
        assert plan["display"] == grt["display"] == dict(require_fullscreen=True, zoom_tolerance=0.02, poll_ms=400)
        assert plan["save"] == grt["save"] == dict(every_trial=True)
        assert set(plan["prolific"]) == {"completion_code"} and (plan["prolific"]["completion_code"] == "" or plan["prolific"]["completion_code"].isalnum())
    page = open(os.path.join(ROOT, "online", "sft_calib", "experiment.js"), encoding="utf-8").read()
    for needle in ('params.get("PROLIFIC_PID")', 'params.get("STUDY_ID")', 'params.get("SESSION_ID")', "https://app.prolific.com/submissions/complete?cc=",
                   "const use = rows.filter(r => !r.void &&", 'command: "finish", participantId: PID', "filterCustom(r => !!r.task)"):
        assert needle in page, needle
    assert "void" in C.COLS and {"void", "void_study"} <= set(C.MAIN_COLS)


def test_void_trials_are_kept_in_the_converted_file_and_left_out_of_the_offline_fit(tmp_path, monkeypatch):
    """A calibration trial during which full screen or zoom was lost is written with its `void` value; the offline fit
    (online/fit_sft_calib.py fit_dim) drops it before it selects trials, as the page's own fit does."""
    import fit_sft_calib as F
    rows = [dict(dim="colour", other="T", is_match=0, key="n", x=20.0, rt=0.8, correct=1, void=v) for v in ("", "", "fullscreen", "zoom", "")]
    seen = {}
    monkeypatch.setattr(F, "fit_points", lambda xs, rts, cs, dim, levels, kw: seen.update(n=len(xs)) or dict(high=1.0, low=0.5, in_range=True, warnings=[], extra={}))
    out = F.fit_dim(rows, "colour", dict(RT_MIN=0.15, RT_MAX=3.0), {})
    assert seen["n"] == 3 and out["n_used"] == 3


# ---- part 3: the double-factorial sets (the nine colour x sound pairings) ----
DFP = MAIN["dfp"]
LAB = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()


GRID = DFP["de_grid"]
PROV = MAIN["levels_provisional"]
assert PROV == COND["levels_provisional"]
cons_of = lambda p: os.path.basename(p).split("_")[1][:-5]                   # noqa: E731   "stimuli/T03_eth3.wav" -> "eth"
LEVEL_SETS = [PROV, dict(de_h=41.7, de_l=18.6, dp_h=3.3, dp_l=1.2), dict(de_h=70.0, de_l=8.0, dp_h=4.5, dp_l=0.4), dict(de_h=25.3, de_l=25.0, dp_h=2.0, dp_l=1.9)]


def test_dfp_sets_are_the_labs_main_task():
    """Every set: 16 probes = AA x4, one difference x2 each, two differences x1 each (the lab's set_probes), each probe
    naming its colour and its sound in the set by the lab's COND table, keyed "same" only for AA."""
    import make_sft_calib_stimuli as G
    assert G.DFP_PLAN_LINE in LAB, "set_probes in the lab program has changed: look at online/make_sft_calib_stimuli.py set_probes again"
    K = G.lab_constants()
    assert PROV == dict(de_h=K["PROV_DE_H"], de_l=K["PROV_DE_L"], dp_h=K["PROV_DPRIME_H"], dp_l=K["PROV_DPRIME_L"])
    assert [st["block"] for st in DFP["sets"]] == [0] * DFP["n_practice_sets"] + [1] * DFP["n_sets"]
    want = dict(AA=4, HA=2, LA=2, AH=2, AL=2, HH=1, LH=1, HL=1, LL=1)
    assert len(want) == 9 and sum(want.values()) == K["PROBES_PER_SET"] == DFP["probes_per_set"]
    for st in DFP["sets"]:
        names = [q["cond_name"] for q in st["probes"]]
        assert {n: names.count(n) for n in want} == want and [q["probe"] for q in st["probes"]] == list(range(1, 17))
        for q in st["probes"]:
            name, col_key, snd_key = K["COND"][q["condition"]]
            assert (q["cond_name"], q["col_key"], q["snd_key"]) == (name, col_key, snd_key) and col_key[5] == snd_key[5]     # colour and sound of the SAME studied item
            assert q["answer_same"] == int(name == "AA")
            assert q["col_level"] == ("A" if col_key.endswith("target") else col_key[-1]) and q["snd_level"] == ("A" if "target" in snd_key else snd_key[7])
            # the lab's label: sound letter first in the single-difference cells, COLOUR letter first in LH and HL
            # (inherited from the original program; SIC / MIC do not depend on it, a per-dimension grouping by letter does)
            assert name == (q["col_level"] + q["snd_level"] if name in ("LH", "HL") else q["snd_level"] + q["col_level"])
            # a probe that shows a studied sound has one file; one that shows a foil has a file for every consonant that can be it
            if q["snd_level"] == "A":
                assert "file" in q and "files" not in q
            else:
                assert "file" not in q and list(q["files"]) == [f[0] for f in st[f"audio{snd_key[5]}_foils"]]
        assert sorted((q["col_level"], q["snd_level"]) for q in st["probes"]) == sorted(
            [("A", "A")] * 4 + [(c, s_) for c in "AHL" for s_ in "AHL" if (c, s_) != ("A", "A") and "A" in (c, s_)] * 2 + [(c, s_) for c in "HL" for s_ in "HL"])


def test_dfp_tables_hold_every_stimulus_a_participants_levels_can_select():
    """Plan version 5. Colour: one foil every 0.5 dE from the lowest to the highest value a session can ask for, each
    within the lab's tolerance (find_colour_at: 0.5) of its grid value and never a studied colour. Sound: the 14
    consonants that are not studied, in the lab table's order, in the studied talker's voice."""
    import make_sft_calib_stimuli as G
    assert GRID[0] == min(min(LEVELS_COLOUR), PROV["de_l"]) and GRID[-1] == max(LEVELS_COLOUR) and len(GRID) == 129
    assert all(abs((b - a) - 0.5) < 1e-9 for a, b in zip(GRID, GRID[1:]))
    for st in DFP["sets"]:
        studied = [cons_of(st["audio1_target_file"]), cons_of(st["audio2_target_file"])]
        assert len(set(studied)) == 2
        for i in (1, 2):
            assert len(st[f"color{i}_grid"]) == len(st[f"color{i}_grid_de"]) == len(GRID)
            assert all(abs(d - g) <= 0.5 + 1e-9 for d, g in zip(st[f"color{i}_grid_de"], GRID))
            assert st["color1_target"] not in st[f"color{i}_grid"] and st["color2_target"] not in st[f"color{i}_grid"]
            foils = st[f"audio{i}_foils"]
            assert [(f[0], f[1]) for f in foils] == [(c, d) for c, d in G.DPRIME[studied[i - 1]] if c not in studied] and len(foils) == 14
            talker = os.path.basename(st[f"audio{i}_target_file"]).split("_")[0]
            assert all(f[2] == f"stimuli/{talker}_{f[0]}3.wav" for f in foils)


@pytest.mark.parametrize("lv", LEVEL_SETS)
def test_levels_pick_the_stimuli_the_lab_would_pick(lv):
    """resolve_set (the converter's; the page's resolveSet is the same rule, checked in the browser test): the sound foil is
    the one the lab's foil_for returns, the colour foil is the table entry nearest to the level, and H and L of one
    studied item are never the studied item itself."""
    import make_sft_calib_stimuli as G
    from adaptive_vawm_EN import foil_for
    for st in DFP["sets"]:
        R = C.resolve_set(st, GRID, lv)
        studied = [cons_of(st["audio1_target_file"]), cons_of(st["audio2_target_file"])]
        for i in (1, 2):
            for lev, de, dp in (("H", lv["de_h"], lv["dp_h"]), ("L", lv["de_l"], lv["dp_l"])):
                foil, d = foil_for(G.DPRIME, studied[i - 1], dp, avoid=studied)
                assert (R[f"audio{i}_{lev}_foil"], R[f"audio{i}_{lev}_dprime"]) == (foil, d)
                assert R[f"audio{i}_{lev}_file"] == os.path.dirname(st[f"audio{i}_target_file"]) + "/" + os.path.basename(st[f"audio{i}_target_file"]).split("_")[0] + f"_{foil}3.wav"
                assert foil not in studied
                j = min(range(len(GRID)), key=lambda k: (abs(GRID[k] - de), k))
                assert (R[f"color{i}_{lev}"], R[f"color{i}_{lev}_de"]) == (st[f"color{i}_grid"][j], st[f"color{i}_grid_de"][j])
                assert abs(R[f"color{i}_{lev}_de"] - de) <= 0.75 + 1e-9                    # 0.25 to the nearest grid value + the lab's 0.5 tolerance
        assert [R[k] for k in ("color1_target", "color2_target", "audio1_target_file", "audio2_target_file")] == [st[k] for k in ("color1_target", "color2_target", "audio1_target_file", "audio2_target_file")]


def test_dfp_foils_and_noise():
    """Seeds are the lab's; within a set no two presentations share a noise sample; every file a probe can play is in a bundle."""
    packed = {f for files in DFP["bundle_groups"].values() for f in files}
    for st in DFP["sets"]:
        assert st["snd_seed_s1"] == str(sft_noise.seed_for("study", st["block"], st["set"], "s1"))
        assert st["snd_seed_s2"] == str(sft_noise.seed_for("study", st["block"], st["set"], "s2"))
        seeds = [st["snd_seed_s1"], st["snd_seed_s2"]]
        for q in st["probes"]:
            assert q["snd_seed_probe"] == str(sft_noise.seed_for("probe", st["block"], st["set"], q["probe"]))
            seeds.append(q["snd_seed_probe"])
            for f in ([q["file"]] if "file" in q else list(q["files"].values())):
                assert os.path.basename(f) in packed, f
        assert len(set(seeds)) == 18 and {os.path.basename(st["file_s1"]), os.path.basename(st["file_s2"])} <= packed
    assert all(len(files) <= 100 for files in DFP["bundle_groups"].values()) and len(packed) == 610


def dfp_rows(lv, source="colour fit; sound fit"):
    """The rows the page writes for part 3 when the participant's levels are lv."""
    out = []
    for st in DFP["sets"]:
        R = C.resolve_set(st, GRID, lv)
        for k, q in enumerate(reversed(st["probes"]), 1):                    # shown in another order than the plan's
            miss = q["cond_name"] == "LL"
            i = q["snd_key"][5]
            row = dict(task="sft_dfp", snr_db=COND["snr_db"], block=st["block"], set=st["set"], probe=k, plan_probe=q["probe"], condition=q["condition"],
                       cond_name=q["cond_name"], col_level=q["col_level"], snd_level=q["snd_level"], targetCol=R[q["col_key"]], targetAud=R[q["snd_key"]],
                       probe_file=q["file"] if q["snd_level"] == "A" else q["files"][R[f"audio{i}_{q['snd_level']}_foil"]],
                       col_de=0 if q["col_level"] == "A" else R[f"color{i}_{q['col_level']}_de"], snd_dprime=0 if q["snd_level"] == "A" else R[f"audio{i}_{q['snd_level']}_dprime"],
                       snd_seed_probe=q["snd_seed_probe"], snd_seed_s1=st["snd_seed_s1"], snd_seed_s2=st["snd_seed_s2"],
                       dfp_de_h=lv["de_h"], dfp_de_l=lv["de_l"], dfp_dp_h=lv["dp_h"], dfp_dp_l=lv["dp_l"], levels_source=source,
                       key="null" if miss else ("y" if q["answer_same"] else "n"), rt="null" if miss else 1200, correct="null" if miss else 1)
            row.update({kk: R[kk] for kk in C.SET_KEYS})
            out.append(row)
    return out


def test_converter_writes_the_dfp_sets_in_the_labs_main_format(tmp_path, monkeypatch):
    lv = LEVEL_SETS[1]
    rows = dfp_rows(lv)
    src = tmp_path / "P20990101_000000_sft_calib.csv"
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    os.makedirs(tmp_path / "data")
    dst = C.convert_main(str(src), "TEST03", MAIN)
    out = list(csv.DictReader(open(dst, encoding="utf-8")))
    assert os.path.basename(dst) == "TEST03_simple_main_online.csv" and list(out[0]) == C.MAIN_COLS
    assert C.MAIN_COLS[:12] == ["participant", "block", "set", "probe", "condition", "cond_name", "targetCol", "targetAud", "correct", "ResponseBox.keys",
                                "ResponseBox.rt", "snd_seed_probe"]         # the lab's row (SFT_WM_nochange_EN.py:436-441), then its set columns
    assert len(out) == 16 * len(DFP["sets"]) and {r["ResponseBox.rt"] for r in out} == {"", "1.2"}
    assert sum(r["cond_name"] == "LL" and r["ResponseBox.keys"] == "" for r in out) == len(DFP["sets"])
    assert {(r["dfp_de_h"], r["dfp_de_l"], r["dfp_dp_h"], r["dfp_dp_l"]) for r in out} == {("41.7", "18.6", "3.3", "1.2")} and "41.7/18.6" in out[0]["levels"]
    # what a level means on the screen is in the file: a studied item shows no difference, a foil shows its own
    assert all((float(r["col_de"]) == 0) == (r["col_level"] == "A") and (float(r["snd_dprime"]) == 0) == (r["snd_level"] == "A") for r in out)
    assert all(abs(float(r["col_de"]) - (41.7 if r["col_level"] == "H" else 18.6)) <= 0.75 for r in out if r["col_level"] != "A")
    # a row whose stimuli are not what the plan gives for the levels it names is refused: another sound, or other levels
    for n, (old, new) in enumerate(((rows[20]["targetAud"], "stimuli/T01_zz3.wav"), (",18.6,", ",19.6,")), 4):
        bad = tmp_path / f"bad{n}.csv"
        bad.write_text(src.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
        with pytest.raises(SystemExit, match="do not match"):
            C.convert_main(str(bad), f"TEST0{n}", MAIN)


def test_converter_writes_the_browsers_fits_in_the_labs_layout(tmp_path, monkeypatch):
    extra = dict(method="lnrm_ogival+b0", rule="points(x50, plateau0.9)", x50_median=18.6, plateau_median=41.7, rhat_max=1.004, divergences=2, fit_seconds=1.2)
    rows = [dict(task="sft_fit", participant="P20990101_000000", version=5, dim="colour", high=41.7, low=18.6, in_range=1, n_used=46, false_alarm=0.0625, source="fit", fit_ms=1213,
                 warnings="[]", extra=json.dumps(extra), native_english=1, wired_headphones=1, night_light_off=1, local_hour=14.5, forced_colors=0, style_changed=0),
            dict(task="sft_fit", participant="P20990101_000000", version=5, dim="audio", high=4.3, low=1.0, in_range="null", n_used=3, false_alarm="null",
                 source="provisional: too few usable trials (3, or all answered alike)", fit_ms=0, warnings="[]", extra="{}", native_english=1, wired_headphones=1, night_light_off=1,
                 local_hour=14.5, forced_colors=0, style_changed=0)]
    src = tmp_path / "fits.csv"
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    os.makedirs(tmp_path / "data")
    out = json.load(open(C.convert_fits(str(src), "TEST05"), encoding="utf-8"))
    assert (out["colour"]["high"], out["colour"]["low"], out["colour"]["in_range"], out["colour"]["n_used"], out["colour"]["source"]) == (41.7, 18.6, True, 46, "fit")
    assert out["colour"]["extra"]["rhat_max"] == 1.004 and out["colour"]["fit_seconds"] == 1.21
    assert out["audio"]["in_range"] is None and out["audio"]["source"].startswith("provisional") and out["audio"]["extra"] == dict(dprime_high=4.3, dprime_low=1.0)
    assert out["info"]["screening"] == dict(native_english="1", wired_headphones="1", night_light_off="1") and out["info"]["display"]["local_hour"] == "14.5"
    assert C.convert_fits(str(tmp_path / "P20990101_000000_sft_calib.csv") if False else str(src), "TEST05") is not None      # the same content may be written again
