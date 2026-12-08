"""stimuli/snr3/ and stimuli/snr0/: the pre-mixed tokens are exactly what the manifest says, and exactly what sft_noise would mix.
+3 dB was the experiment's session SNR from 2026-11-26, 0 dB is since 2026-12-09 (DECISIONS 38)."""
import csv
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import make_premixed_stimuli as M  # noqa: E402
import sft_noise  # noqa: E402


def rows(snr):
    return list(csv.DictReader(open(os.path.join(ROOT, "stimuli", f"snr{snr:g}", "manifest.csv"), encoding="utf-8")))


@pytest.mark.parametrize("snr", [3.0, 0.0])
def test_one_file_per_token_at_that_snr(snr):
    r = rows(snr)
    assert len(r) == 192 and {x["source"] for x in r} == set(M.sources())
    assert all(float(x["snr_db"]) == snr and abs(float(x["realised_snr_db"]) - snr) < 0.05 for x in r)
    assert all(float(x["duration_s"]) < 1.0 for x in r)                 # the experiment plays 1 s per item (DECISIONS 24)
    assert all(x["seed"] == str(sft_noise.seed_for("premix", x["source"], snr, 1)) for x in r)


@pytest.mark.parametrize("snr", [3.0, 0.0])
def test_files_match_the_manifest_and_rebuild_bit_identically(snr):
    assert M.check(snr) == []
