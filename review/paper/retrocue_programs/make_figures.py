"""Figures of the note "Retro-cue programs: an introduction" (retrocue_programs.tex).

    python review/paper/retrocue_programs/make_figures.py
    -> fig_grt_sequence, fig_grt_trial_types, fig_sft_sequence   (.pdf and .png, next to this file)

Durations, the cue mix and the counts are read from the two lab programs GRTv3_retrocue_EN.py and
SFT_WM_retrocue_EN.py (regular expressions on their text; the programs are not run). The screens are schematic: a
light background, example colours, sizes not to scale. Which item gets which shape and noise kind is one example of
the re-dealing that happens on every trial (GRT) or set (SFT)."""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GRT = open(os.path.join(ROOT, "GRTv3_retrocue_EN.py"), encoding="utf-8").read()
SFT = open(os.path.join(ROOT, "SFT_WM_retrocue_EN.py"), encoding="utf-8").read()


def num(src, pattern):
    m = re.search(pattern, src, re.M)
    assert m, pattern
    return float(m.group(1))


G = dict(cue=num(GRT, r"^\s+CUE_DUR\s+= ([\d.]+)"), gap=num(GRT, r"^\s+CUE_GAP\s+= ([\d.]+)"), mask=num(GRT, r"^\s+MASK_DUR\s+= ([\d.]+)"),
         fix=num(GRT, r"^\s+Fix_Dur = ([\d.]+)"), per_cell=int(num(GRT, r"^\s+N_PER_CELL = (\d+)")), block=int(num(GRT, r"^\s+BLOCK_SIZE = (\d+)")),
         practice=int(num(GRT, r"^\s+N_PRACTICE\s+= (\d+)")))
G_START = [float(v) for v in re.search(r"^\s+START = \[([\d., ]+)\]", GRT, re.M).group(1).split(",")]
G_MIX = {k: int(v) for k, v in re.findall(r"'(valid|invalid|none)': (\d+)", re.search(r"^\s+CUE_MIX\s+= (\{.*\})", GRT, re.M).group(1))}
assert G_MIX == {"valid": 2, "invalid": 1, "none": 1} and G_START == [0.3, 1.3, 2.3, 3.3] and G["gap"] == 0.0
G_DUR = G_START[1] - G_START[0]
S = dict(cue=num(SFT, r"^CUE_DUR = ([\d.]+)"), window=num(SFT, r"^RESP_WINDOW = ([\d.]+)"), snr=num(SFT, r"^SND_SNR_DB = ([\d.]+)"),
         probes=int(num(SFT, r"^PROBES_PER_SET = (\d+)")), fix=num(SFT, r"present\(fix\.draw, ([\d.]+)\)"), study=num(SFT, r"present\(left\.draw, ([\d.]+)\)"),
         sound=num(SFT, r"present\(None, ([\d.]+), play=s1\)"), probe=num(SFT, r"while clock\.getTime\(\) < ([\d.]+):"))
S_MIX = {k: int(v) for k, v in re.findall(r"(valid|invalid|none)=(\d+)", re.search(r"^CUE_MIX = dict\((.*?)\)", SFT, re.M).group(1))}
assert S_MIX == G_MIX and S["cue"] == G["cue"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})
INK, GREY, FILL, CUEG = "#1a1a1a", "#8a8a8a", "#f3f3f3", "#b5b5b5"
BLUE, PINK = "#5b7fc4", "#b56aa6"                       # example colours only (the program's two colours are set per participant)
TEAL, ORANGE = "#2a9d8f", "#e07a3f"                     # SFT example colours
HEAD = "#2f5f8f"


def shape(ax, kind, x, y, r, fc, ec=INK, lw=1.0, z=3):
    if kind == "square":
        ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc=fc, ec=ec, lw=lw, zorder=z))
    elif kind == "circle":
        ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))
    elif kind == "diamond":
        ax.add_patch(Polygon([(x, y + 1.1 * r), (x + 1.1 * r, y), (x, y - 1.1 * r), (x - 1.1 * r, y)], fc=fc, ec=ec, lw=lw, zorder=z))
    elif kind == "frame":
        ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc="none", ec=ec, lw=lw, zorder=z))


def cross(ax, x, y, s):
    ax.plot([x - s, x + s], [y, y], color=INK, lw=1.3, zorder=3); ax.plot([x, x], [y - s, y + s], color=INK, lw=1.3, zorder=3)


def screen(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc=FILL, ec=INK, lw=1.2, zorder=2))
    return x + w / 2, y + h / 2


def corner(cx, cy, w, h, q):                          # q: 0 upper right, 1 upper left, 2 lower left, 3 lower right (the program's slot order)
    dx, dy = 0.27 * w, 0.27 * h
    return [(cx + dx, cy + dy), (cx - dx, cy + dy), (cx - dx, cy - dy), (cx + dx, cy - dy)][q]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# One example trial of the GRT program. item i: colour = i & 1, sound level = i >> 1 (0 = high SNR, 1 = low SNR).
ITEMS = [dict(col=BLUE, cname="color 1", snr="high SNR", shape="circle", kind="pulsing", quad=1),
         dict(col=PINK, cname="color 2", snr="high SNR", shape="square", kind="steady", quad=3),
         dict(col=BLUE, cname="color 1", snr="low SNR", shape="square", kind="pulsing", quad=0),
         dict(col=PINK, cname="color 2", snr="low SNR", shape="circle", kind="steady", quad=2)]
assert sorted((i["shape"], i["kind"]) for i in ITEMS) == sorted((s, k) for s in ("square", "circle") for k in ("steady", "pulsing"))
ORDER = [2, 0, 3, 1]                                   # the order in which the four items are studied in this example


def fig_grt_sequence():
    fig = plt.figure(figsize=(13.0, 4.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.0); ax.set_ylim(0, 4.6); ax.axis("off")
    w, h, y0, gap = 1.22, 1.22, 2.2, 0.19
    names = [f"Fixation\n{G['fix']:g} s"] + [f"Study {k + 1}\n{G_DUR:g} s" for k in range(4)] + [f"Mask\n{G['mask']:g} s", "Start circle\nuntil held", f"Retro-cue\n{G['cue']:g} s", "Response\nuntil the click"]
    x = 0.28
    for k, name in enumerate(names):
        cx, cy = screen(ax, x, y0, w, h)
        ax.text(cx, y0 + h + 0.12, name, ha="center", va="bottom", fontsize=12.5, color=INK, linespacing=1.15)
        r = 0.17
        if k == 0:
            cross(ax, cx, cy, 0.09)
        elif 1 <= k <= 4:
            it = ITEMS[ORDER[k - 1]]
            px, py = corner(cx, cy, w, h, it["quad"])
            shape(ax, it["shape"], px, py, r, it["col"])
            ax.text(cx, y0 - 0.14, f"{it['cname']}, {it['shape']}\n/bi/ at {it['snr']}\nin {it['kind']} noise", ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        elif k == 5:
            for q in range(4):
                px, py = corner(cx, cy, w, h, q)
                ax.add_patch(Rectangle((px - r, py - r), 2 * r, 2 * r, fc="#d9d9d9", ec=GREY, lw=0.8, hatch="xxxx", zorder=3))
            ax.text(cx, y0 - 0.14, "pattern on the four\ncorners, masking noise", ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        elif k == 6:
            ax.add_patch(Circle((cx, cy), 0.11, fc="white", ec=INK, lw=1.3, zorder=3))
            ax.text(cx, y0 - 0.14, "left button pressed\non the circle and\nkept down", ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        elif k == 7:
            cued = ITEMS[2]
            shape(ax, cued["shape"], cx, cy, r, CUEG)
            ax.text(cx, y0 - 0.14, f"grey {cued['shape']} and\n{cued['kind']} noise alone\n(no syllable, no color)", ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        else:
            for q in range(4):
                px, py = corner(cx, cy, w, h, q)
                shape(ax, "frame", px, py, r, None)
            tgt = ITEMS[2]
            shape(ax, tgt["shape"], cx, cy, 0.13, tgt["col"])
            ax.text(cx, y0 - 0.14, "probe on the centre,\nfour empty frames:\nclick where it was", ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        x += w + gap
    ax.add_patch(FancyArrowPatch((0.28, 1.05), (12.72, 1.05), arrowstyle="-|>", mutation_scale=22, linewidth=2.2, color=INK))
    ax.text(12.72, 0.85, "time", ha="right", va="top", fontsize=13, color=INK)
    ax.text(0.28, 0.72, "Every trial studies all four items (two colors x two sound levels), one per corner, in a new order.\n"
                        "The four shape x noise combinations (square / circle x steady / pulsing) are dealt to the four items again on every trial.",
            ha="left", va="top", fontsize=11.5, color=INK, linespacing=1.3)
    ax.text(0.28, 4.38, "GRT retro-cue program: one trial with a valid cue", fontsize=15.5, color=HEAD, ha="left", va="center")
    save(fig, "fig_grt_sequence")


def fig_grt_trial_types():
    fig = plt.figure(figsize=(11.6, 7.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 11.6); ax.set_ylim(0, 7.6); ax.axis("off")
    cols = [0.25, 2.55, 4.55, 6.55, 8.55]
    for xh, name in zip(cols, ("Studied (all four,\nshown one by one)", "Retro-cue", "Probe", "Correct answer", "Scoring")):
        ax.text(xh + (0.65 if xh < 8 else 0.0), 7.35, name, ha="center" if xh < 8 else "left", va="top", fontsize=13, color=HEAD, linespacing=1.15)
    w = h = 1.3
    tgt = 2
    rows = [("Valid", f"{G_MIX['valid']} of 4", 2, "cue fits the probed item"),
            ("Invalid", f"{G_MIX['invalid']} of 4", 3, "cue fits another item"),
            ("No cue", f"{G_MIX['none']} of 4", None, "fixation cross, no sound")]
    score = ["correct / other", "correct / intrusion (the corner\nof the cued item) / other", "correct / other\n(the reference level)"]
    for r_i, (name, share, cued, note) in enumerate(rows):
        y = 5.0 - r_i * 2.05
        ax.text(0.25, y + h + 0.1, f"{name}  ({share} trials)", fontsize=13, color=INK, ha="left", va="bottom", fontweight="bold")
        cx, cy = screen(ax, cols[0], y, w, h)                                     # the study display, all four at once for the drawing
        for it in ITEMS:
            px, py = corner(cx, cy, w, h, it["quad"])
            shape(ax, it["shape"], px, py, 0.19, it["col"])
            ax.text(px, py, "P" if it["kind"] == "pulsing" else "S", ha="center", va="center", fontsize=9.5, color="white", zorder=5, fontweight="bold")
        cx, cy = screen(ax, cols[1], y, w, h)
        if cued is None:
            cross(ax, cx, cy, 0.1)
        else:
            shape(ax, ITEMS[cued]["shape"], cx, cy, 0.19, CUEG)
            ax.text(cx, cy, "P" if ITEMS[cued]["kind"] == "pulsing" else "S", ha="center", va="center", fontsize=9.5, color=INK, zorder=5, fontweight="bold")
        ax.text(cx, y - 0.08, note, ha="center", va="top", fontsize=10.5, color=INK)
        cx, cy = screen(ax, cols[2], y, w, h)
        shape(ax, ITEMS[tgt]["shape"], cx, cy, 0.15, ITEMS[tgt]["col"])
        ax.text(cx, cy, "P", ha="center", va="center", fontsize=8.5, color="white", zorder=5, fontweight="bold")
        for q in range(4):
            px, py = corner(cx, cy, w, h, q)
            shape(ax, "frame", px, py, 0.19, None, ec=GREY, lw=0.8)
        cx, cy = screen(ax, cols[3], y, w, h)
        for q in range(4):
            px, py = corner(cx, cy, w, h, q)
            hit = q == ITEMS[tgt]["quad"]
            shape(ax, "frame", px, py, 0.19, None, ec="#1f8a4c" if hit else GREY, lw=2.6 if hit else 0.8)
            if cued not in (None, tgt) and q == ITEMS[cued]["quad"]:
                shape(ax, "frame", px, py, 0.19, None, ec="#c0392b", lw=2.0)
                ax.text(px, py, "x", ha="center", va="center", fontsize=11, color="#c0392b", zorder=5)
        ax.text(cols[4], y + h / 2, score[r_i], ha="left", va="center", fontsize=11.5, color=INK, linespacing=1.25)
    ax.text(0.25, 0.5, "S = the item's noise is steady, P = pulsing. Green frame: the corner where the probed item was studied. Red frame: the corner of the cued item.\n"
                        "The probe is drawn as the item was studied (shape, color, its sound in its kind of noise); the program can also draw it in a neutral form.",
            ha="left", va="top", fontsize=10.8, color=INK, linespacing=1.3)
    save(fig, "fig_grt_trial_types")


def fig_sft_sequence():
    fig = plt.figure(figsize=(13.0, 5.0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.0); ax.set_ylim(0, 5.0); ax.axis("off")
    w, h, y0, gap = 1.22, 1.0, 2.45, 0.17
    names = [f"Fixation\n{S['fix']:g} s", f"Color 1\n{S['study']:g} s", f"Color 2\n{S['study']:g} s", f"Syllable 1\n{S['sound']:g} s", f"Syllable 2\n{S['sound']:g} s",
             f"Fixation\n{S['fix']:g} s", f"Retro-cue\n{S['cue']:g} s", f"Probe\n{S['probe']:g} s", f"Y / N\nwithin {S['window']:g} s"]
    notes = ["", "pair 1: circle", "pair 2: square", "pair 1: [C1]\nin pulsing noise", "pair 2: [C2]\nin steady noise", "",
             "grey circle and\npulsing noise alone\n(fits pair 1)", "color and syllable,\nbuilt from pair 1", "counted from\nprobe onset"]
    x = 0.28; xs = []
    for k, (name, note) in enumerate(zip(names, notes)):
        if k == 5:
            x += 0.22
        cx, cy = screen(ax, x, y0, w, h); xs.append(x)
        ax.text(cx, y0 + h + 0.12, name, ha="center", va="bottom", fontsize=12.5, color=INK, linespacing=1.15)
        if k in (0, 5):
            cross(ax, cx, cy, 0.09)
        elif k == 1:
            shape(ax, "circle", cx - 0.27, cy, 0.2, TEAL)
        elif k == 2:
            shape(ax, "square", cx + 0.27, cy, 0.2, ORANGE)
        elif k in (3, 4):
            ax.text(cx, cy, "sound only", ha="center", va="center", fontsize=10.5, color=GREY, style="italic")
        elif k == 6:
            shape(ax, "circle", cx, cy, 0.2, CUEG)
        elif k == 7:
            shape(ax, "circle", cx, cy, 0.2, TEAL)
        else:
            ax.text(cx, cy, "Y = both studied\nN = something\nchanged", ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.2)
        ax.text(cx, y0 - 0.12, note, ha="center", va="top", fontsize=10.8, color=INK, linespacing=1.2)
        x += w + gap
    for a, b, lab in ((0, 4, "Study phase, once per set"), (5, 8, f"Test phase, {S['probes']} probes per set")):
        ax.plot([xs[a], xs[b] + w], [4.3, 4.3], color=HEAD, lw=2.0)
        ax.text((xs[a] + xs[b] + w) / 2, 4.36, lab, ha="center", va="bottom", fontsize=13, color=HEAD)
    ax.add_patch(FancyArrowPatch((0.28, 1.35), (12.72, 1.35), arrowstyle="-|>", mutation_scale=22, linewidth=2.2, color=INK))
    ax.text(12.72, 1.15, "time", ha="right", va="top", fontsize=13, color=INK)
    ax.text(0.28, 1.05, "In every set one pair is the circle and the other the square, and one pair's syllable is in steady noise and the other's in pulsing noise;\n"
                       f"the two assignments are drawn independently for each set. Every sound is at {S['snr']:g} dB signal-to-noise ratio.\n"
                       "Invalid cue: the grey shape and noise of the OTHER pair. No cue: the fixation cross stays for the same time and nothing is played.",
            ha="left", va="top", fontsize=11.5, color=INK, linespacing=1.3)
    ax.text(0.28, 4.8, "SFT retro-cue program: one set, one probe with a valid cue", fontsize=15.5, color=HEAD, ha="left", va="center")
    save(fig, "fig_sft_sequence")


if __name__ == "__main__":
    fig_grt_sequence()
    fig_grt_trial_types()
    fig_sft_sequence()
