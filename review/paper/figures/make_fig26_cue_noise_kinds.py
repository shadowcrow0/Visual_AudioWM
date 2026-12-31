"""fig26: what the cue's sound could be, measured on the real [bi] token of the GRT programs.

    python review/paper/figures/make_fig26_cue_noise_kinds.py        # writes fig26_cue_noise_kinds.png / .pdf next to this file

Question (researcher, 2026-12-31): the retro-cue is "a grey shape + a noise". Should the two noises differ in WAVEFORM
(two kinds of noise at the same amount) or in LOUDNESS (the two noise amounts the task already uses)?

A  long-term spectrum of the token and of five kinds of noise, each scaled to the same overall SNR by the rule of
   snr_audio.mix_components (speech RMS / noise RMS over the stretch where the speech is)
B  the SNR inside five frequency bands for each kind: equal overall SNR is not equal masking
C  the loudness option: level of the noise alone at the two noise amounts of an example pair (+6 / -6 dB; the real
   pair comes from each participant's calibration), after the program's fixed-output-level scaling

Everything is computed from stimuli/kutlu_mcmurray_2024/cv/beachpeach1_cv.wav through snr_audio. Nothing here was
listened to: how well two kinds can be told apart, and what the band differences do to hearing [b] or [p], is not measured."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import snr_audio as sa                                            # noqa: E402

TOKEN, SNR, EXAMPLE = "bi", 0.0, 6.0
BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
INK, GREY = "#1a1a1a", "#8a8a8a"
COL = {"speech-shaped, steady (now)": "#2f5f8f", "speech-shaped, pulsing 16 Hz": "#7b4ea3", "white": "#c0392b", "low-pass < 1 kHz": "#2e7d4f",
       "high-pass > 1 kHz": "#b9770e"}
PULSE_HZ = 16.0

sr, speech = sa._load_speech()
x = speech[TOKEN]
n = len(x)
rng = np.random.default_rng(20261231)
f = np.fft.rfftfreq(n, 1.0 / sr)


def kind(name):
    """One sample of each kind of noise, as long as the token, scaled to SNR over the token (the program's rule)."""
    if name.startswith("speech"):
        y = sa.speech_shaped_noise(n, rng)
        if "pulsing" in name:                                     # same spectrum, loudness going up and down PULSE_HZ times a second
            y = y * (1 + np.sin(2 * np.pi * PULSE_HZ * np.arange(n) / sr + rng.uniform(0, 2 * np.pi)))
    else:
        Y = np.fft.rfft(rng.standard_normal(n))
        if name.startswith("low"):
            Y[f >= 1000] = 0
        elif name.startswith("high"):
            Y[f < 1000] = 0
        y = np.fft.irfft(Y, n=n)
    return y * (sa._rms(x) / 10 ** (SNR / 20)) / sa._rms(y)


def band_power(y):
    P = np.abs(np.fft.rfft(y)) ** 2
    return np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS])


def smooth_db(y, width=200.0):
    P = np.abs(np.fft.rfft(y)) ** 2
    k = max(1, int(width / (f[1] - f[0])))
    return 10 * np.log10(np.convolve(P, np.ones(k) / k, mode="same") + 1e-20)


N_AVG = 40                                                        # average over noise samples: one sample is itself noisy
band_snr, spectra = {}, {}
for name in COL:
    bp = np.mean([band_power(kind(name)) for _ in range(N_AVG)], axis=0)
    band_snr[name] = 10 * np.log10(band_power(x) / np.maximum(bp, 1e-30))
    spectra[name] = np.mean([smooth_db(kind(name)) for _ in range(8)], axis=0)
share = 100 * band_power(x) / band_power(x).sum()

# the loudness option: the noise alone, at the output level the program gives it
level = {}
for s in (+EXAMPLE, -EXAMPLE):
    _, sp, nz, lead = sa.mix_components(TOKEN, s, np.random.default_rng(1))
    seg = slice(lead, lead + n)
    level[s] = (20 * np.log10(sa._rms(nz[seg])), 20 * np.log10(sa._rms(sp[seg])))

fig = plt.figure(figsize=(13.2, 4.4))
a = fig.add_axes([0.055, 0.15, 0.27, 0.68])
ref = smooth_db(x).max()
a.plot(f / 1000, smooth_db(x) - ref, color=INK, linewidth=2.0, label="the [bi] token")
for name, c in COL.items():
    a.plot(f / 1000, spectra[name] - ref, color=c, linewidth=1.3, label=name)
a.set_xlim(0, min(8, sr / 2000)); a.set_ylim(-70, 8)
a.set_xlabel("frequency (kHz)", fontsize=10); a.set_ylabel("level (dB, token peak = 0)", fontsize=10)
a.set_title("A  Same overall SNR (0 dB), five kinds of noise", fontsize=11, loc="left")
a.legend(fontsize=7.8, frameon=False, loc="lower left", ncol=1, borderaxespad=0.1)

b = fig.add_axes([0.395, 0.15, 0.31, 0.68])
w = 0.16
for i, (name, c) in enumerate(COL.items()):
    v = np.clip(band_snr[name], -40, 40)
    b.bar(np.arange(len(BANDS)) + (i - 2) * w, v, w, color=c, label=name)
b.axhline(0, color=GREY, linewidth=0.8)
b.set_xticks(range(len(BANDS)))
b.set_xticklabels([f"{lo / 1000:g}-{hi / 1000:g} kHz\n({s:.0f}%)" for (lo, hi), s in zip(BANDS, share)], fontsize=8.3)
b.set_ylabel("SNR inside the band (dB; bars cut at +40 / -40)", fontsize=9.5)
b.set_xlabel("frequency band (in brackets: its share of the token's power)", fontsize=9.5)
b.set_title("B  Equal overall SNR is not equal masking", fontsize=11, loc="left")
b.set_ylim(-45, 45)

c_ax = fig.add_axes([0.775, 0.15, 0.21, 0.68])
labels = [f"+{EXAMPLE:g} dB item\n(answer [bi])", f"-{EXAMPLE:g} dB item\n(answer [pi])"]
nz_levels = [level[+EXAMPLE][0], level[-EXAMPLE][0]]
base = min(nz_levels) - 3
c_ax.bar([0, 1], [v - base for v in nz_levels], 0.55, bottom=base, color=["#9db7d1", "#2f5f8f"])
for i, v in enumerate(nz_levels):
    c_ax.text(i, v + 0.25, f"{v:.1f} dB", ha="center", va="bottom", fontsize=9.5, color=INK)
c_ax.set_xticks([0, 1]); c_ax.set_xticklabels(labels, fontsize=8.8)
c_ax.set_ylabel("level of the noise alone (dB re full scale)", fontsize=9.5)
c_ax.set_ylim(base, max(nz_levels) + 2.5)
c_ax.set_title(f"C  Loudness as the cue: {nz_levels[1] - nz_levels[0]:.1f} dB apart", fontsize=11, loc="left")
for ax in (a, b, c_ax):
    ax.tick_params(labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.text(0.055, 0.945, "What could the sound of the retro-cue be? Computed on the real [bi] token; example noise amounts in C; nothing was listened to.",
         fontsize=10, color=GREY, ha="left", va="center")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "fig26_cue_noise_kinds." + ext), dpi=200, facecolor="white")
print("sr", sr, "| token", round(n / sr, 3), "s | share of token power per band (%)", np.round(share, 1))
for name in COL:
    print(f"{name:30s} band SNR (dB)", np.round(band_snr[name], 1))
print("noise alone, dB re full scale:", {k: round(v[0], 2) for k, v in level.items()}, "| difference", round(nz_levels[1] - nz_levels[0], 2))
