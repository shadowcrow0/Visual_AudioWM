"""Figure: the procedure of the GRT experiment WITHOUT a cue (lab program GRTv3_nocue_EN.py): one trial and the session.

    python review/paper/figures/make_fig20_grt_nocue_procedure.py      # writes fig20_grt_nocue_procedure.png next to this file

Every duration, size, position and count is read from GRTv3_nocue_EN.py (regular expressions on its text; the script is
not run). The two colours are examples taken from agrt_colour_lut.json; in a session they come from the calibration."""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})          # PDF: the standard Times font; PNG: Times New Roman if installed, else its metric twin
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = open(os.path.join(ROOT, "GRTv3_nocue_EN.py"), encoding="utf-8").read()


def num(pattern):
    m = re.search(pattern, SRC, re.M)
    assert m, pattern
    return float(m.group(1))


FIX = num(r"^\s*Fix_Dur = (\.?\d[\d.]*)")
START = [float(x) for x in re.search(r"^\s*START = \[([^\]]+)\]", SRC, re.M).group(1).split(",")]
DUR = num(r"^\s*DUR\s*=\s*([\d.]+)")
MASK = num(r"^\s*MASK_DUR\s*=\s*([\d.]+)")
FB = num(r"^\s*FEEDBACK_SEC\s*=\s*([\d.]+)")
SIZE = num(r"^\s*MASK_SIZE\s*=\s*([\d.]+)")                       # the items, the mask patches and the frames are all 4 deg
RADIUS = num(r"^\s*MOUSE_START_RADIUS\s*=\s*([\d.]+)")
D = num(r"^\s*d = ([\d.]+) / np\.sqrt\(2\)") / 2 ** 0.5
N_MP, N_COL, N_SND = int(num(r"^\s*N_MOUSE_PRACTICE\s*=\s*(\d+)")), int(num(r"^\s*N_ADAPT_COL = (\d+)")), int(num(r"^\s*N_ADAPT_SND = (\d+)"))
N_PRAC, PER_CELL, BLOCK = int(num(r"^\s*N_PRACTICE\s*=\s*(\d+)")), int(num(r"^\s*N_PER_CELL = (\d+)")), int(num(r"^\s*BLOCK_SIZE = (\d+)"))
N_MAIN = 16 * PER_CELL
FIX_SNR = num(r"^\s*ADAPT_FIX_SNR = ([\d.]+)")

LUT = json.load(open(os.path.join(ROOT, "agrt_colour_lut.json"), encoding="utf-8"))
def colour(arc):
    return LUT["hex"][int(round((arc - LUT["arc_min"]) / LUT["step"]))]
C = [colour(-8.0), colour(+8.0)]                                   # example pair; a session's pair comes from the calibration
POS = {"UR": (D, D), "UL": (-D, D), "BL": (-D, -D), "BR": (D, -D)}
# an example trial: which item sits where, and the order of presentation. item = colour bit + 2 * sound bit
WHERE = {"UL": 0, "BR": 3, "UR": 1, "BL": 2}
ORDER = ["UL", "BR", "UR", "BL"]
TARGET = "UR"
SOUND = ["clear /bi/", "noisy /bi/"]
BG, INK, MUTED = "#808080", "#1f2a2e", "#5f6b6f"


def screen(ax):
    ax.set_xlim(-13, 13); ax.set_ylim(-10.5, 10.5); ax.set_aspect("equal")
    ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#3a4447"); s.set_linewidth(1.0)


def square(ax, where, fill=None, lw=0.0, edge="white"):
    x, y = POS[where] if isinstance(where, str) else where
    ax.add_patch(Rectangle((x - SIZE / 2, y - SIZE / 2), SIZE, SIZE, facecolor=fill if fill else "none", edgecolor=edge, linewidth=lw))


def caption(ax, title, sub):
    ax.set_title(title, fontsize=9.5, color=INK, pad=5, fontweight="bold")
    ax.text(0.5, -0.09, sub, transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color=INK, linespacing=1.35)


fig = plt.figure(figsize=(15.5, 8.3), dpi=200)
fig.patch.set_facecolor("white")
fig.text(0.035, 0.955, "GRT without a cue: one trial", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.925, "lab program GRTv3_nocue_EN.py   |   screen positions and sizes to scale (degrees of visual angle)", fontsize=9.5, color=MUTED)

n = 9
left, right, top, h = 0.035, 0.985, 0.60, 0.25
w = (right - left) / n
axes = [fig.add_axes([left + i * w + 0.006, top, w - 0.012, h]) for i in range(n)]
for ax in axes:
    screen(ax)

# 1 fixation
axes[0].text(0, 0, "+", color="white", ha="center", va="center", fontsize=15)
caption(axes[0], "Fixation", f"{FIX:g} s")
# 2-5 the four studied items, one per corner
for k, where in enumerate(ORDER):
    ax, item = axes[1 + k], WHERE[where]
    square(ax, where, fill=C[item & 1])
    x, y = POS[where]
    dy = (SIZE / 2 + 1.5) * (1 if y < 0 else -1)                 # the label goes on the inner side of the square, so it stays on the screen
    ax.text(x, y + dy, SOUND[item >> 1], color="white", ha="center", va="center", fontsize=6.8, style="italic")
    caption(ax, f"Study item {k + 1}", f"{DUR:g} s: colour + sound\nat {START[k]:g}-{START[k] + DUR:g} s")
# 6 mask
ax = axes[5]
for where in POS:
    x, y = POS[where]
    ax.add_patch(Rectangle((x - SIZE / 2, y - SIZE / 2), SIZE, SIZE, facecolor="#b9b9b9", edgecolor="none", hatch="xxxxx", linewidth=0))
caption(ax, "Mask", f"{MASK:g} s: noise patches\n+ noise sound")
# 7 start circle
ax = axes[6]
ax.add_patch(Circle((0, 0), RADIUS, facecolor="white", edgecolor="none"))
caption(ax, "Start circle", "press the left button\non the circle and\nkeep it down")
# 8 the response screen: probe + four empty frames
ax = axes[7]
for where in POS:
    square(ax, where, lw=0.9)
square(ax, (0, 0), fill=C[WHERE[TARGET] & 1])
ax.text(0, -SIZE / 2 - 1.5, SOUND[WHERE[TARGET] >> 1] + " (once)", color="white", ha="center", va="center", fontsize=6.8, style="italic")
tx, ty = POS[TARGET]
ax.add_patch(FancyArrowPatch((1.6, 1.6), (tx - 1.2, ty - 1.2), arrowstyle="-|>", mutation_scale=9, color="white", linewidth=1.0, linestyle=(0, (3, 2))))
caption(ax, "Probe + response", "probe at the centre,\nfour empty frames: drag to\nwhere THIS item was,\nlet go, click")
# 9 feedback
ax = axes[8]
for where in POS:
    square(ax, where, lw=0.9)
square(ax, TARGET, lw=3.2)
ax.text(0, 0, "Correct\nThe correct corner\nis framed.", color="white", ha="center", va="center", fontsize=6.6, linespacing=1.3)
caption(ax, "Feedback", f"{FB:g} s: calibration\nand practice only;\nnone in the main task")

# arrows between screens
for i in range(n - 1):
    x = left + (i + 1) * w
    fig.add_artist(FancyArrowPatch((x - 0.0045, top + h / 2), (x + 0.0045, top + h / 2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, color=MUTED, linewidth=0.9))

# time line under the first six screens
ty0 = 0.425
tl = fig.add_axes([left, ty0, right - left, 0.03]); tl.axis("off"); tl.set_xlim(0, n); tl.set_ylim(0, 1)
edges = [0.0, FIX] + [s + DUR for s in START] + [START[-1] + DUR + MASK]
tl.plot([0.04, 5.96], [0.5, 0.5], color=INK, linewidth=1.1)
for i, t in enumerate(edges):
    xx = min(max(i, 0.04), 5.96)
    tl.plot([xx, xx], [0.2, 0.8], color=INK, linewidth=1.1)
    tl.text(xx, -0.55, f"{t:g} s", ha="center", va="top", fontsize=8.2, color=INK)
tl.plot([6.04, 8.96], [0.5, 0.5], color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)))
tl.text(7.5, -0.55, "from here on the participant sets the pace", ha="center", va="top", fontsize=8.2, color=MUTED)

# ---------------------------------------------------------------- the session
fig.text(0.035, 0.335, "The session", fontsize=15, fontweight="bold", color=INK)
blocks = [
    (f"Mouse practice\n{N_MP} trials", "largest colour difference\nfeedback; not scored", "#eef1f0"),
    (f"Colour calibration\n{N_COL} trials", f"adaptive (Psi): two colours at +/-x\nall four sounds the same clear /bi/ (+{FIX_SNR:g} dB)\nfeedback", "#e3eef5"),
    (f"Sound calibration\n{N_SND} trials", "adaptive (Psi): two noise levels at +/-s dB\nall four squares the same colour\nfeedback", "#e3eef5"),
    (f"Practice\n{N_PRAC} trials", "the participant's own two colours\nand two noise levels\nfeedback", "#eef1f0"),
    (f"Main task\n{N_MAIN} trials = {N_MAIN // BLOCK} blocks x {BLOCK}", f"{PER_CELL} per item x serial position\nno feedback\nrest after each block", "#f6ead2"),
]
bw, bh, by = (right - left - 4 * 0.022) / 5, 0.165, 0.125
for i, (head, body, fill) in enumerate(blocks):
    x = left + i * (bw + 0.022)
    fig.add_artist(FancyBboxPatch((x, by), bw, bh, transform=fig.transFigure, boxstyle="round,pad=0.0,rounding_size=0.008", facecolor=fill, edgecolor="#9aa5a8", linewidth=0.9))
    fig.text(x + bw / 2, by + bh - 0.018, head, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK, linespacing=1.3)
    fig.text(x + bw / 2, by + 0.016, body, ha="center", va="bottom", fontsize=8.4, color=INK, linespacing=1.4)
    if i < 4:
        fig.add_artist(FancyArrowPatch((x + bw + 0.003, by + bh / 2), (x + bw + 0.019, by + bh / 2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1.0))

fig.text(0.035, 0.068, "Every trial of every phase is the trial shown above. Each trial presents all four items once (2 colours x 2 sounds); which item goes to which corner and the order "
         "of presentation are drawn at random on every trial.", fontsize=8.6, color=INK)
fig.text(0.035, 0.040, "The two sounds are one recording of /bi/ at a high and at a low signal-to-noise ratio. The colours here are an example pair "
         "(8 units either side of the anchor on the colour axis); in a session both pairs come from that participant's calibration.", fontsize=8.6, color=INK)

out = os.path.join(HERE, "fig20_grt_nocue_procedure.png")
fig.savefig(out, dpi=200, facecolor="white")
fig.savefig(out[:-4] + ".pdf", facecolor="white")          # the same figure as a PDF (vector)
print("wrote", out, "|", dict(FIX=FIX, START=START, DUR=DUR, MASK=MASK, FB=FB, SIZE=SIZE, RADIUS=RADIUS, D=round(D, 3),
                              N=(N_MP, N_COL, N_SND, N_PRAC, N_MAIN, BLOCK), colours=C))
