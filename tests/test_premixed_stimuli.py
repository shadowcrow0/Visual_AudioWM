"""stimuli/snr3/: the pre-mixed +3 dB tokens are exactly what the manifest says, and exactly what sft_noise would mix."""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import make_premixed_stimuli as M  # noqa: E402
import sft_noise  # noqa: E402


def rows():
    return list(csv.DictReader(open(os.path.join(ROOT, "stimuli", "snr3", "manifest.csv"), encoding="utf-8")))


def test_one_file_per_token_at_3_db():
    r = rows()
    assert len(r) == 192 and {x["source"] for x in r} == set(M.sources())
    assert all(x["snr_db"] == "3" and abs(float(x["realised_snr_db"]) - 3.0) < 0.05 for x in r)
    assert all(float(x["duration_s"]) < 1.0 for x in r)                 # the experiment plays 1 s per item (DECISIONS 24)
    assert all(x["seed"] == str(sft_noise.seed_for("premix", x["source"], 3.0, 1)) for x in r)


def test_files_match_the_manifest_and_rebuild_bit_identically():
    assert M.check(3.0) == []
