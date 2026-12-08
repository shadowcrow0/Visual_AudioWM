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
    assert len(D.upload_list("sft_calib")) == 15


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
    assert COND["version"] == 2
