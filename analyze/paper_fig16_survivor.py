"""Figure for the paper's selective-influence paragraph (review/paper/appendix_calibration.tex, Figure "survivor"):
survivor functions of correct RTs in EN01's first main task, by SOUND level.

    python analyze/paper_fig16_survivor.py [main_csv] [--out PNG]

Solid: the double-change cells pooled by the probe's sound level; dashed: the single-channel cells HA vs LA (sound
differs, colour studied). The levels are what was presented (_common.probe_levels), not the letters of cond_name:
sound H = HH + LH and sound L = HL + LL, because in the lab's labels LH is colour L + sound H (DECISIONS 37).
The figure this replaces (made before 2026-12-09) pooled HH + HL vs LH + LL, which is the COLOUR split.
Figure text in English. Numbers printed are the ones the paragraph quotes.
"""
import argparse
import os

import numpy as np

import _common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("main_csv", nargs="?", default="data/EN01_s001_2026-11-18_10h16.05_simple_main.csv")
    ap.add_argument("--out", default=os.path.join(C.ROOT, "review", "paper", "figures", "fig16_sound_survivor_functions.png"))
    a = ap.parse_args()
    sic = C.load_sic()
    _, m = C.load_main(a.main_csv)
    ok = m[(m.correct == 1) & m.rt.between(*C.RT_WINDOW)]
    dbl, dbl_all = ok[(ok.col_level != "A") & (ok.snd_level != "A")], m[(m.col_level != "A") & (m.snd_level != "A")]
    H, L = dbl[dbl.snd_level == "H"].rt.values, dbl[dbl.snd_level == "L"].rt.values
    ha = ok[(ok.col_level == "A") & (ok.snd_level == "H")].rt.values
    la = ok[(ok.col_level == "A") & (ok.snd_level == "L")].rt.values
    assert set(dbl[dbl.snd_level == "H"].cond_name) == {"HH", "LH"} and set(dbl[dbl.snd_level == "L"].cond_name) == {"HL", "LL"}
    p = {k: sic._ks_one_sided(x, y, d)[1] for k, (x, y, d) in dict(pred=(H, L, "greater"), viol=(H, L, "less"), pred1=(ha, la, "greater"), viol1=(ha, la, "less")).items()}
    accH, accL = dbl_all[dbl_all.snd_level == "H"].correct.mean(), dbl_all[dbl_all.snd_level == "L"].correct.mean()
    print(f"double-change cells by sound level: n {len(H)}/{len(L)}, median {np.median(H):.3f}/{np.median(L):.3f} s, "
          f"predicted p = {p['pred']:.3f}, violation p = {p['viol']:.3f}; HA vs LA: {p['pred1']:.3f} / {p['viol1']:.3f}; accuracy H {accH:.3f} vs L {accL:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 200, "axes.unicode_minus": False})
    t = np.linspace(0.3, 2.0, 600)
    S = lambda v: np.array([np.mean(v > tt) for tt in t])                      # noqa: E731
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(t, S(H), color="#c0392b", lw=2, label=f"sound H (HH + LH), n = {len(H)}, median {np.median(H):.2f} s")
    ax.plot(t, S(L), color="#2471a3", lw=2, label=f"sound L (HL + LL), n = {len(L)}, median {np.median(L):.2f} s")
    ax.plot(t, S(ha), color="#c0392b", lw=1.1, ls="--", label=f"HA (sound only, H), n = {len(ha)}")
    ax.plot(t, S(la), color="#2471a3", lw=1.1, ls="--", label=f"LA (sound only, L), n = {len(la)}")
    ax.text(0.98, 0.62, f"one-sided KS, double-change cells\npredicted S_H < S_L (H faster):  p = {p['pred']:.2f}\nviolation S_H > S_L (L faster):  p = {p['viol']:.2f}\n"
                        f"single-channel HA vs LA\npredicted:  p = {p['pred1']:.2f}\nviolation:  p = {p['viol1']:.2f}\naccuracy H {accH:.2f}  vs  L {accL:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, family="monospace")
    ax.set_xlabel("t (s)"); ax.set_ylabel("S(t) = P(correct RT > t)"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("EN01 main task: survivor functions of correct RTs, sound H vs sound L", loc="left", fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(a.out); plt.close(fig)
    print("wrote", os.path.relpath(a.out, C.ROOT))


if __name__ == "__main__":
    main()
