"""線上校準前測：兩場（不同 SNR）的命中率和換算曲線畫在同一張圖上。

    python analyze/calib_pilot_compare_fig.py [--a P20261201_151106:3] [--b CAL01:6]

讀：data/<id>_sound_perception_dprime_snr<dB>.csv（online/pavlovia_to_perception_csv.py 轉好的；x_acoustic 是該場 SNR 下的頻譜圖差別）
算：每一場的換算曲線  P(答不一樣 | x) = FA + (1 - FA - lam) / (1 + exp(-(x - x50)/s))，FA 用「相同」題量到的誤報（不擬合），
    沒作答的題不算；每 1 dB 一格的命中率 ± 1 SE。算法同 acoustic_scale_listener_curve.py 的 fit。
出：review/figures/fig49_calib_pilot_snr3_vs_snr6.png（圖上文字用英文）、analyze/out/calib_pilot_compare.json
注意：兩場是不同的人、不同的 SNR，人和 SNR 分不開。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import _common as C
import acoustic_scale_listener_curve as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDGES = np.arange(0.5, 9.0, 1.0)


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def session(spec):
    pid, snr = spec.split(":"); snr = float(snr)
    d = pd.read_csv(os.path.join(ROOT, "data", f"{pid}_sound_perception_dprime_snr{snr:g}.csv"))
    n_all = len(d); d = d[d.key.notna()]
    same, dif = d[d.is_same == 1], d[d.is_same == 0]
    fa = max(1 - same.correct.mean(), 0.5 / len(same))
    x, y = dif.x_acoustic.values.astype(float), dif.correct.values.astype(float)
    f = L.fit(x, y, np.full(len(x), fa))
    b = np.clip(np.searchsorted(EDGES, x, side="right") - 1, 0, len(EDGES) - 2)
    bins = [dict(x=float(x[b == k].mean()), hit=float(y[b == k].mean()), n=int((b == k).sum())) for k in range(len(EDGES) - 1) if (b == k).any()]
    return dict(participant=pid, snr_db=snr, n_trials=n_all, n_no_response=int(n_all - len(d)), n_different=int(len(x)), hit=float(y.mean()),
                false_alarm=float(1 - same.correct.mean()), n_same=int(len(same)), x50=f["x50"], s=f["s"], lam=f["lam"],
                x90=float(f["x50"] + f["s"] * np.log(9)), bins=bins)


if __name__ == "__main__":
    A, B = session(arg("--a", "P20261201_151106:3")), session(arg("--b", "CAL01:6"))
    out = C.out_dir(None); plt = C.setup_plot()
    json.dump([A, B], open(os.path.join(out, "calib_pilot_compare.json"), "w"), indent=1)
    fig, ax = plt.subplots(figsize=(8, 4.8)); xs = np.linspace(0, 8.6, 300)
    for S, col, mk in ((A, "#c0392b", "o"), (B, "#2471a3", "s")):
        fa = max(S["false_alarm"], 1e-3)
        ax.plot(xs, fa + (1 - fa - S["lam"]) / (1 + np.exp(-(xs - S["x50"]) / S["s"])), color=col, lw=2,
                label=f"{S['participant']} at {S['snr_db']:+g} dB: midpoint {S['x50']:.2f} dB, 90% point {S['x90']:.2f} dB, false alarms {S['false_alarm']:.2f}")
        bx = np.array([b["x"] for b in S["bins"]]); bh = np.array([b["hit"] for b in S["bins"]]); bn = np.array([b["n"] for b in S["bins"]])
        ax.errorbar(bx, bh, np.sqrt(bh * (1 - bh) / bn), fmt=mk, color=col, ms=7, capsize=2.5, lw=1)
        ax.plot(-0.25 if S is A else -0.4, S["false_alarm"], mk, mfc="white", mec=col, ms=7)
    ax.set_xlabel("Spectrogram difference between the two syllables in that session's noise, x (dB)")
    ax.set_ylabel('Proportion of "different" responses'); ax.set_ylim(0, 1.03); ax.set_xlim(-0.7, 8.6)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title('Two sessions of the online pre-test (filled: "different" trials per 1-dB bin, +/- 1 SE; open: false alarms on "same" trials)', loc="left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "review", "figures", "fig49_calib_pilot_snr3_vs_snr6.png")); plt.close(fig)
    for S in (A, B):
        print(f"{S['participant']} {S['snr_db']:+g} dB: {S['n_trials']} trials, {S['n_no_response']} without a response; hit {S['hit']:.3f}, false alarms {S['false_alarm']:.3f}; "
              f"x50 {S['x50']:.2f}, x90 {S['x90']:.2f}; bins " + " ".join(f"{b['hit']:.2f}" for b in S["bins"]))
    print("wrote review/figures/fig49_calib_pilot_snr3_vs_snr6.png")
