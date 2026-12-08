"""online/sft_calib/: the online plan is the lab's calibration (same counts, levels, seeds), and its data convert to the lab's format."""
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

COND = json.load(open(os.path.join(ROOT, "online", "sft_calib", "conditions.json"), encoding="utf-8"))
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
    assert D.check_local("sft_calib") == []
    assert len(D.upload_list("sft_calib")) == 16                             # 8 page files + hp + p1..p6 + d1 (part 3)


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
    assert COND["version"] == 4 and COND["snr_db"] == 0.0


# ---- part 3: the double-factorial sets (the nine colour x sound pairings) ----
DFP = COND["dfp"]
LAB = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()


def test_dfp_sets_are_the_labs_main_task():
    """Every set: 16 probes = AA x4, one difference x2 each, two differences x1 each (the lab's set_probes), each probe's
    colour and sound taken from the set by the lab's COND table, keyed "same" only for AA."""
    import make_sft_calib_stimuli as G
    assert G.DFP_PLAN_LINE in LAB, "set_probes in the lab program has changed: look at online/make_sft_calib_stimuli.py set_probes again"
    K = G.lab_constants()
    assert DFP["levels"] == dict(de_h=K["PROV_DE_H"], de_l=K["PROV_DE_L"], dp_h=K["PROV_DPRIME_H"], dp_l=K["PROV_DPRIME_L"])
    assert [st["block"] for st in DFP["sets"]] == [0] * DFP["n_practice_sets"] + [1] * DFP["n_sets"]
    want = dict(AA=4, HA=2, LA=2, AH=2, AL=2, HH=1, LH=1, HL=1, LL=1)
    assert len(want) == 9 and sum(want.values()) == K["PROBES_PER_SET"] == DFP["probes_per_set"]
    for st in DFP["sets"]:
        names = [q["cond_name"] for q in st["probes"]]
        assert {n: names.count(n) for n in want} == want and [q["probe"] for q in st["probes"]] == list(range(1, 17))
        for q in st["probes"]:
            name, col_key, snd_key = K["COND"][q["condition"]]
            assert (q["cond_name"], q["targetCol"], q["targetAud"]) == (name, st[col_key], st[snd_key])
            assert q["answer_same"] == int(name == "AA")
            # col_level / snd_level are what the probe actually is
            assert (q["targetCol"] in (st["color1_target"], st["color2_target"])) == (q["col_level"] == "A")
            assert (q["targetAud"] in (st["audio1_target_file"], st["audio2_target_file"])) == (q["snd_level"] == "A")
            which = "1" if col_key.startswith("color1") else "2"
            assert q["targetCol"] == st[f"color{which}_" + {"A": "target", "H": "H", "L": "L"}[q["col_level"]]]
            assert q["targetAud"] == st[f"audio{which}_" + {"A": "target", "H": "H", "L": "L"}[q["snd_level"]] + "_file"]
            # the lab's label: sound letter first in the single-difference cells, COLOUR letter first in LH and HL
            # (inherited from the original program; SIC / MIC do not depend on it, a per-dimension grouping by letter does)
            assert name == (q["col_level"] + q["snd_level"] if name in ("LH", "HL") else q["snd_level"] + q["col_level"])
        assert sorted((q["col_level"], q["snd_level"]) for q in st["probes"]) == sorted(
            [("A", "A")] * 4 + [(c, s_) for c in "AHL" for s_ in "AHL" if (c, s_) != ("A", "A") and "A" in (c, s_)] * 2 + [(c, s_) for c in "HL" for s_ in "HL"])


def test_dfp_foils_and_noise():
    """No foil consonant is one of the set's two studied consonants; the twelve stimuli of a set are all different; seeds are
    the lab's; within a set no two presentations share a noise sample; the files rebuild from token + SNR + seed."""
    cons = lambda p: os.path.basename(p).split("_")[1]                       # noqa: E731
    for st in DFP["sets"]:
        studied = {cons(st["audio1_target_file"]), cons(st["audio2_target_file"])}
        assert len(studied) == 2 and not studied & {cons(st[k]) for k in ("audio1_H_file", "audio1_L_file", "audio2_H_file", "audio2_L_file")}
        assert len({st[k] for k in ("color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L")}) == 6
        assert st["snd_seed_s1"] == str(sft_noise.seed_for("study", st["block"], st["set"], "s1"))
        assert st["snd_seed_s2"] == str(sft_noise.seed_for("study", st["block"], st["set"], "s2"))
        seeds = [st["snd_seed_s1"], st["snd_seed_s2"]]
        for q in st["probes"]:
            assert q["snd_seed_probe"] == str(sft_noise.seed_for("probe", st["block"], st["set"], q["probe"]))
            seeds.append(q["snd_seed_probe"])
        assert len(set(seeds)) == 18


def test_converter_writes_the_dfp_sets_in_the_labs_main_format(tmp_path, monkeypatch):
    src = tmp_path / "P20990101_000000_sft_calib.csv"
    keys = ["task", "snr_db", "block", "set", "probe", "plan_probe", "condition", "cond_name", "targetCol", "targetAud", "snd_seed_probe", "snd_seed_s1", "snd_seed_s2",
            "key", "rt", "correct"] + C.SET_KEYS
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for st in DFP["sets"]:
            for k, q in enumerate(reversed(st["probes"]), 1):                # shown in another order than the plan's
                miss = q["cond_name"] == "LL"
                row = dict(task="sft_dfp", snr_db=COND["snr_db"], block=st["block"], set=st["set"], probe=k, plan_probe=q["probe"], condition=q["condition"],
                           cond_name=q["cond_name"], targetCol=q["targetCol"], targetAud=q["targetAud"], snd_seed_probe=q["snd_seed_probe"],
                           snd_seed_s1=st["snd_seed_s1"], snd_seed_s2=st["snd_seed_s2"], key="null" if miss else ("y" if q["answer_same"] else "n"),
                           rt="null" if miss else 1200, correct="null" if miss else 1)
                row.update({kk: st[kk] for kk in C.SET_KEYS})
                w.writerow(row)
    monkeypatch.setattr(C, "ROOT", str(tmp_path))
    os.makedirs(tmp_path / "data")
    dst = C.convert_main(str(src), "TEST03", COND)
    rows = list(csv.DictReader(open(dst, encoding="utf-8")))
    assert os.path.basename(dst) == "TEST03_simple_main_online.csv" and list(rows[0]) == C.MAIN_COLS
    assert C.MAIN_COLS[:12] == ["participant", "block", "set", "probe", "condition", "cond_name", "targetCol", "targetAud", "correct", "ResponseBox.keys",
                                "ResponseBox.rt", "snd_seed_probe"]         # the lab's row (SFT_WM_nochange_EN.py:436-441), then its set columns
    assert len(rows) == 16 * len(DFP["sets"]) and {r["ResponseBox.rt"] for r in rows} == {"", "1.2"}
    assert sum(r["cond_name"] == "LL" and r["ResponseBox.keys"] == "" for r in rows) == len(DFP["sets"])
    bad = tmp_path / "bad.csv"
    bad.write_text(src.read_text(encoding="utf-8").replace(DFP["sets"][1]["probes"][0]["targetAud"], "stimuli/T01_zz3.wav", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not match"):
        C.convert_main(str(bad), "TEST04", COND)
