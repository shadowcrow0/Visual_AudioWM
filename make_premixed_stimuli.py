#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_premixed_stimuli.py: the 192 SFT consonant tokens, each already mixed into speech-shaped noise at one SNR.

    python make_premixed_stimuli.py                    # +3 dB (the experiment's SND_SNR_DB until 2026-12-09), one noise sample per token
    python make_premixed_stimuli.py --snr 0            # another SNR -> stimuli/snr0/ (0 dB: the experiment's SND_SNR_DB since 2026-12-09)
    python make_premixed_stimuli.py --versions 3       # three different noise samples per token (v1, v2, v3)
    python make_premixed_stimuli.py --check            # re-mix every file listed in the manifest and compare the bytes

Writes stimuli/snr<dB>/<same file name as the clean token>.wav and stimuli/snr<dB>/manifest.csv
(file, source, snr_db, version, seed, realised_snr_db, duration_s, sha256).

What these files are: exactly what sft_noise.py produces during the experiment (same speech-shaped noise, same SNR
definition, same 150 ms lead and 100 ms tail, same output level), with ONE fixed noise sample per token. The seed is
sft_noise.seed_for("premix", <source file>, <snr>, <version>), so the set is the same on every machine and any file can
be rebuilt from its manifest row: sft_noise.rebuild(source, snr_db, seed, path).

What they are NOT: what the experiment plays. SFT_WM_nochange_EN.py still mixes at run time with a different seed for
every presentation (seed_for(phase, trial, slot); DECISIONS 24), so that the probe is never the same waveform as the
studied item. With ONE pre-mixed file per token, "the probe matches" could be answered from the noise instead of the
consonant. If these files are ever played in an experiment, make at least two versions (--versions 2) and never use
the same version for a studied item and its probe.

Why they are in the repository anyway: so that the stimuli can be heard, inspected and used outside PsychoPy (a web
page, a talk, a phonetics tool) without running the mixer, and so that "what +3 dB sounds like" is a file, not a
description.
"""
import csv
import hashlib
import os
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
import sft_noise  # noqa: E402
from adaptive_vawm_EN import TALKERS, load_dprime, sound_file  # noqa: E402

COLS = ["file", "source", "snr_db", "version", "seed", "realised_snr_db", "duration_s", "sha256"]


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def out_dir(snr):
    return os.path.join("stimuli", f"snr{snr:g}")


def out_name(source, version, n_versions):
    base = os.path.basename(source)
    return base if n_versions == 1 else base.replace(".wav", f"_v{version}.wav")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sources():
    return [sound_file(t, c) for t in TALKERS for c in sorted(load_dprime())]


def build(snr, n_versions):
    # sft_noise's lead / tail are module settings; an analysis script that widens them (acoustic_scale_compute sets the
    # lead to 450 ms) must not have been imported into this process, or the files would not be the experiment's.
    if (sft_noise.NOISE_LEAD_MS, sft_noise.NOISE_TAIL_MS) != (150.0, 100.0):
        raise SystemExit(f"sft_noise lead / tail is {sft_noise.NOISE_LEAD_MS} / {sft_noise.NOISE_TAIL_MS} ms, not the experiment's 150 / 100")
    d = out_dir(snr)
    os.makedirs(d, exist_ok=True)
    rows = []
    for src in sources():
        for v in range(1, n_versions + 1):
            seed = sft_noise.seed_for("premix", src, snr, v)
            path = os.path.join(d, out_name(src, v, n_versions))
            sft_noise.rebuild(src, snr, seed, path)
            with wave.open(path) as w:
                dur = w.getnframes() / w.getframerate()
            rows.append(dict(file=path.replace(os.sep, "/"), source=src, snr_db=f"{snr:g}", version=v, seed=str(seed),
                             realised_snr_db=f"{sft_noise.realised_snr(src, snr, seed):.3f}", duration_s=f"{dur:.3f}", sha256=sha(path)))
    with open(os.path.join(d, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    r = [float(x["realised_snr_db"]) for x in rows]
    t = [float(x["duration_s"]) for x in rows]
    size = sum(os.path.getsize(x["file"]) for x in rows)
    print(f"{len(rows)} files at {snr:+g} dB in {d}/ ({size / 1e6:.1f} MB): realised SNR {min(r):.3f} to {max(r):.3f} dB, "
          f"duration {min(t):.2f} to {max(t):.2f} s; manifest.csv written")
    return rows


def check(snr):
    """Every manifest row: the file is there, has the listed hash, and re-mixing (source, snr, seed) gives the same bytes."""
    d = out_dir(snr)
    rows = list(csv.DictReader(open(os.path.join(d, "manifest.csv"), encoding="utf-8")))
    bad = []
    tmp = os.path.join(d, "_check.wav")
    for x in rows:
        if not os.path.exists(x["file"]) or sha(x["file"]) != x["sha256"]:
            bad.append(x["file"] + ": missing or changed"); continue
        sft_noise.rebuild(x["source"], float(x["snr_db"]), int(x["seed"]), tmp)
        if sha(tmp) != x["sha256"]:
            bad.append(x["file"] + ": does not rebuild to the same bytes")
    if os.path.exists(tmp):
        os.remove(tmp)
    listed = {os.path.basename(x["file"]) for x in rows}
    extra = sorted(f for f in os.listdir(d) if f.endswith(".wav") and f not in listed)
    bad += [f"{d}/{f}: not in the manifest" for f in extra]
    print(f"{len(rows)} files checked in {d}/: " + ("all present, hashes match, every one rebuilds bit-identically" if not bad else f"{len(bad)} problem(s)"))
    for b in bad[:20]:
        print("   " + b)
    return bad


if __name__ == "__main__":
    SNR = float(arg("--snr", 3.0))
    if "--check" in sys.argv:
        sys.exit(1 if check(SNR) else 0)
    build(SNR, int(arg("--versions", 1)))
