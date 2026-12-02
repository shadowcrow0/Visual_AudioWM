"""噪音到底是什麼：頻譜是不是語音形、SNR 是不是設定的值、和白噪音差在哪。

    python analyze/noise_check.py [--snr 6]

回答的問題（2026-12-02）：「你確定你的噪音是 SNR 嗎？聽起來像白噪音，很容易過濾。」
讀：stimuli/T??_<子音>3.wav（192 個），經 sft_noise（實驗用的混音程式；這裡不改它任何設定）
算：
  1. 語音的長期平均頻譜、實際產生出來的噪音的頻譜、同樣總音量的白噪音的頻譜。
  2. 整體 SNR 設成 --snr 時，每個倍頻帶裡的 SNR：用我們的噪音，和改用白噪音各是多少。
     語音形噪音的用意就是每個頻帶的 SNR 大致相同，所以沒有哪個頻帶可以靠濾波「躲開」噪音。
  3. 每個音檔實際量到的 SNR（定義：語音有效段的 RMS 對 同一段噪音的 RMS）。
  4. 音節前三分之一（多半是子音）與後三分之二（多半是母音）各自的 SNR：整體 SNR 主要由母音決定。
出：analyze/out/noise_check.json；review/figures/fig47_noise_spectrum.png、fig48_noise_band_snr.png（圖上文字用英文）
"""
import glob
import json
import os
import sys

import numpy as np

import _common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import sft_noise as sn  # noqa: E402

BANDS = [125, 250, 500, 1000, 2000, 4000]                 # 倍頻帶中心 (Hz)；6.5 kHz 以上超出部分音檔的取樣範圍
CLASS = {**{c: "stops" for c in "ptkbdg"}, **{c: "fricatives" for c in ("f", "theta", "s", "sh", "v", "eth", "z", "zh")}, "m": "nasals", "n": "nasals"}


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def psd(x, sr, nfft=1024):
    """平均功率譜密度（每 Hz），Hann 窗、半重疊。"""
    win = np.hanning(nfft)
    segs = [x[i:i + nfft] * win for i in range(0, len(x) - nfft, nfft // 2)]
    P = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segs], axis=0) / (sr * (win ** 2).sum())
    return np.fft.rfftfreq(nfft, 1 / sr), P


def band_power(f, P, fc):
    m = (f >= fc / 2 ** 0.5) & (f < fc * 2 ** 0.5)
    return P[m].sum() * (f[1] - f[0])


if __name__ == "__main__":
    snr = float(arg("--snr", 6.0))
    assert (sn.NOISE_LEAD_MS, sn.NOISE_TAIL_MS) == (150.0, 100.0)
    out = C.out_dir(None); plt = C.setup_plot()
    files = sorted(os.path.relpath(f, ROOT) for f in glob.glob(sn.STIM_GLOB))
    rng = np.random.default_rng(1)

    # 1. 頻譜：語音（各音檔有效段的平均）、我們的噪音（實際產生的）、白噪音。都先定到同樣的 RMS。
    fg = np.linspace(0, 7500, 481)
    Ps, Pn = np.zeros_like(fg), np.zeros_like(fg)
    band = {k: {fc: [] for fc in BANDS} for k in ("speech", "ours", "white")}
    realised, part = [], {}
    for wav in files:
        seed = sn.seed_for("noise_check", wav)
        sr, sp, nz, span = sn.mix_components(wav, snr, seed)
        s, n = sp[span], nz[span]
        realised.append(20 * np.log10(np.sqrt((s ** 2).mean()) / np.sqrt((n ** 2).mean())))
        w = rng.standard_normal(len(n)); w *= np.sqrt((n ** 2).mean()) / np.sqrt((w ** 2).mean())      # 同樣總音量的白噪音
        f, p_s = psd(s, sr); _, p_n = psd(n, sr); _, p_w = psd(w, sr)
        Ps += np.interp(fg, f, p_s, right=0); Pn += np.interp(fg, f, p_n, right=0)
        for fc in BANDS:
            band["speech"][fc].append(band_power(f, p_s, fc)); band["ours"][fc].append(band_power(f, p_n, fc)); band["white"][fc].append(band_power(f, p_w, fc))
        # 4. 前三分之一對後三分之二
        k = len(s) // 3
        cons = os.path.basename(wav).split("_")[1][:-5]
        for name, sl in (("first_third", slice(0, k)), ("last_two_thirds", slice(k, None))):
            part.setdefault(CLASS[cons], {}).setdefault(name, []).append(10 * np.log10((s[sl] ** 2).mean() / (n[sl] ** 2).mean()))
    Ps /= len(files); Pn /= len(files)
    Pw = np.full_like(fg, Pn[(fg > 100) & (fg < 7000)].sum() / ((fg > 100) & (fg < 7000)).sum())      # 白噪音：同樣總功率、每 Hz 一樣

    band_snr = {k: {fc: float(10 * np.log10(np.sum(band["speech"][fc]) / np.sum(band[k][fc]))) for fc in BANDS} for k in ("ours", "white")}
    shape = {k: {fc: float(10 * np.log10(np.sum(band[k][fc]) / np.sum(band[k][500]))) for fc in BANDS} for k in ("speech", "ours", "white")}
    parts = {c: {k: float(np.mean(v)) for k, v in d.items()} for c, d in part.items()}
    R = dict(snr_db=snr, n_files=len(files), realised_snr_db=dict(min=float(min(realised)), max=float(max(realised)), mean=float(np.mean(realised))),
             octave_band_level_re_500Hz_db=shape, octave_band_snr_db=band_snr, snr_by_part_db=parts)
    json.dump(R, open(os.path.join(out, "noise_check.json"), "w"), indent=1)
    print(f"{len(files)} files, overall SNR set to {snr:+g} dB; measured {min(realised):.3f} to {max(realised):.3f} dB")
    print("octave-band level relative to the 500 Hz band (dB):")
    for k in ("speech", "ours", "white"):
        print(f"   {k:7s} " + "  ".join(f"{fc}: {shape[k][fc]:+5.1f}" for fc in BANDS))
    print("SNR inside each octave band (dB):")
    for k in ("ours", "white"):
        print(f"   {k:7s} " + "  ".join(f"{fc}: {band_snr[k][fc]:+5.1f}" for fc in BANDS))
    print("SNR of the first third / the last two thirds of the syllable (dB):")
    for c in ("stops", "fricatives", "nasals"):
        print(f"   {c:10s} {parts[c]['first_third']:+5.1f} / {parts[c]['last_two_thirds']:+5.1f}")

    # 圖 47：頻譜
    m = (fg >= 80) & (fg <= 7000); ref = 10 * np.log10(Ps[m].max())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(fg[m], 10 * np.log10(Ps[m]) - ref, color="#2c3e50", lw=2.2, label="Speech (average of the 192 syllables)")
    ax.plot(fg[m], 10 * np.log10(Pn[m]) - ref + snr, color="#c0392b", lw=2.0, ls="--", label=f"Our noise, as generated (shifted up {snr:g} dB to overlay)")
    ax.plot(fg[m], 10 * np.log10(Pw[m]) - ref, color="#7f8c8d", lw=2.0, ls=":", label="White noise with the same total power as our noise")
    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000, 2000, 4000, 7000]); ax.set_xticklabels(["100", "250", "500", "1k", "2k", "4k", "7k"])
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Level per Hz (dB re speech peak)"); ax.set_ylim(-50, 5)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("The noise has the spectrum of the speech, not a flat (white) spectrum", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "review", "figures", "fig47_noise_spectrum.png")); plt.close(fig)

    # 圖 48：每個倍頻帶的 SNR
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(len(BANDS))
    for k, (key, col, lab) in enumerate((("ours", "#c0392b", "Our noise (speech-shaped)"), ("white", "#7f8c8d", "White noise at the same overall SNR"))):
        v = [band_snr[key][fc] for fc in BANDS]
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for u, h in zip(x + (k - 0.5) * 0.38, v):
            ax.text(u, h + (0.6 if h >= 0 else -0.6), f"{h:+.0f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8.5)
    ax.axhline(snr, color="#2c3e50", lw=1, ls="--", label=f"Overall SNR ({snr:+g} dB)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{fc} Hz" if fc < 1000 else f"{fc // 1000} kHz" for fc in BANDS]); ax.set_xlabel("Octave band")
    ax.set_ylabel("SNR inside the band (dB)"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_ylim(-16, 21)
    ax.set_title("With speech-shaped noise no frequency band escapes the noise; with white noise the low bands would", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "review", "figures", "fig48_noise_band_snr.png")); plt.close(fig)
    print("wrote analyze/out/noise_check.json, review/figures/fig47_noise_spectrum.png, fig48_noise_band_snr.png")
