"""SNR 的正負是什麼意思：同一個音節配上 +6、+3、0、-3、-6 dB 的噪音，語音和噪音分開畫。

    python analyze/snr_meaning_fig.py [--token T01_sh3]

讀：stimuli/<token>.wav，經 sft_noise.mix_components（實驗的混音；回傳已經定好相對音量的語音和噪音兩個成分）
出：review/figures/fig50_what_snr_db_means.png（圖上文字用英文）
畫法：每一列把語音的 RMS 定成 1，所以語音在每一列一樣大，噪音隨 SNR 變大或變小。
      實驗實際播放時整段會再定到固定音量，所以聽起來不是「噪音越來越大聲」，而是「語音在裡面佔的比例越來越小」。
"""
import os
import sys

import numpy as np

import _common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import sft_noise as sn  # noqa: E402

SNRS = [6.0, 3.0, 0.0, -3.0, -6.0]

if __name__ == "__main__":
    token = sys.argv[sys.argv.index("--token") + 1] if "--token" in sys.argv else "T01_sh3"
    wav = f"stimuli/{token}.wav"
    assert (sn.NOISE_LEAD_MS, sn.NOISE_TAIL_MS) == (150.0, 100.0)
    plt = C.setup_plot()
    fig, ax = plt.subplots(len(SNRS), 1, figsize=(8.6, 8.2), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.22))
    for a, snr in zip(ax, SNRS):
        sr, sp, nz, span = sn.mix_components(wav, snr, sn.seed_for("snr_meaning", wav))       # same noise sample in every row
        k = np.sqrt((sp[span] ** 2).mean())
        t = np.arange(len(sp)) / sr
        a.plot(t, nz / k, color="#c0392b", lw=0.4, alpha=0.85, label="noise")
        a.plot(t, sp / k, color="#2c3e50", lw=0.5, alpha=0.9, label="speech")
        ratio = 10 ** (snr / 20)
        word = "speech = noise" if snr == 0 else (f"speech is {ratio:.1f}x the noise" if snr > 0 else f"noise is {1 / ratio:.1f}x the speech")
        a.set_title(f"SNR {snr:+g} dB:  {word}  (average amplitude)".replace("+0 dB", "0 dB"), loc="left", fontsize=10)
        a.set_yticks([]); a.set_ylim(-6.5, 6.5)
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax[-1].set_xlabel("Time (s)")
    fig.suptitle(f"What the sign of the SNR means ({token}; the speech is drawn at the same size in every row)", x=0.01, y=0.94, ha="left", fontsize=11.5)
    out = os.path.join(ROOT, "review", "figures", "fig50_what_snr_db_means.png")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT))
