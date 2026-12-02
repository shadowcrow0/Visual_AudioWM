"""預先混好的 +3 dB 音檔長什麼樣：同一個音節，加噪音之前與之後的波形和頻譜圖。

    python analyze/premixed_stimuli_fig.py [--token T01_b3] [--snr 3]

讀：stimuli/<token>.wav（乾淨）、stimuli/snr<dB>/<token>.wav（make_premixed_stimuli.py 產生的）
出：review/figures/fig46_premixed_snr3_before_after.png
圖只是讓人看見「+3 dB 是多少噪音」，不做任何統計。圖上的文字用英文（使用者 2026-12-02 指定）。
"""
import os
import sys
import wave

import numpy as np

import _common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def read(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float) / 32768.0
    return sr, x


def spectrogram(x, sr, nfft=256, hop=32):
    win = np.hanning(nfft)
    frames = np.array([x[i:i + nfft] * win for i in range(0, len(x) - nfft, hop)])
    S = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-9)
    t = (np.arange(frames.shape[0]) * hop + nfft / 2) / sr
    f = np.fft.rfftfreq(nfft, 1 / sr)
    return t, f, S


if __name__ == "__main__":
    token = arg("--token", "T01_b3")
    snr = float(arg("--snr", 3.0))
    plt = C.setup_plot()
    sr, clean = read(os.path.join(ROOT, "stimuli", token + ".wav"))
    sr2, noisy = read(os.path.join(ROOT, "stimuli", f"snr{snr:g}", token + ".wav"))
    assert sr == sr2
    lead = 0.150                                           # 混好的檔在語音前面多 150 ms 噪音（sft_noise.NOISE_LEAD_MS）
    # 混音時整段會重新定到固定音量，所以兩個檔的振幅不能直接比；各自除以自己的最大值再畫
    fig, ax = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6], hspace=0.12, wspace=0.08))
    dur = len(noisy) / sr
    for k, (x, off, title) in enumerate(((clean, lead, "Original file (clean)"), (noisy, 0.0, f"Pre-mixed file ({snr:+g} dB)"))):
        t = np.arange(len(x)) / sr + off
        ax[0, k].plot(t, x / np.abs(x).max(), color="#2c3e50", lw=0.5)
        ax[0, k].set_title(title, loc="left", fontsize=11)
        ax[0, k].set_ylim(-1.1, 1.1); ax[0, k].set_yticks([])
        ts, f, S = spectrogram(x, sr)
        ax[1, k].pcolormesh(ts + off, f / 1000, S, vmin=S.max() - 60, vmax=S.max(), cmap="magma", shading="auto", rasterized=True)
        ax[1, k].set_xlabel("Time (s; speech starts at 0.15 s)"); ax[1, k].set_xlim(0, dur)
        for a in (ax[0, k], ax[1, k]):
            a.axvline(lead, color="#27ae60", lw=1.0, ls="--")
            a.axvline(lead + len(clean) / sr, color="#27ae60", lw=1.0, ls="--")
    ax[0, 0].set_ylabel("Waveform"); ax[1, 0].set_ylabel("Frequency (kHz)"); ax[1, 1].set_yticks([])
    fig.suptitle(f"{token} before and after adding noise. Green dashed lines: start and end of the speech;\nthe noise starts 0.15 s before it and ends 0.10 s after it.", x=0.01, y=1.03, ha="left", fontsize=12)
    out = os.path.join(ROOT, "review", "figures", f"fig46_premixed_snr{snr:g}_before_after.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("寫出：", os.path.relpath(out, ROOT))
