"""Figure for discussion: a PROPOSED GRT trial in which the TARGET ITEM is shown before the study phase (a pre-cue).

    python review/paper/figures/make_fig23_grt_target_precue_proposal.py     # writes fig23_grt_target_precue_proposal.png

Nothing here is a program yet. The researcher described the design on 2026-12-29: before the study phase the target
(a colour + a sound) is shown; the four items then appear as before; at the end the four options come in shuffled
places and the target is to be found among them. The study phase takes its numbers from
online/grt_calib/conditions.json; what the description left open is drawn with a question mark and listed."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})          # PDF: the standard Times font; PNG: Times New Roman if installed, else its metric twin
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
COND = json.load(open(os.path.join(ROOT, "online", "grt_calib", "conditions.json"), encoding="utf-8"))
T, G = COND["timing"], COND["geometry"]
LUT = json.load(open(os.path.join(ROOT, "agrt_colour_lut.json"), encoding="utf-8"))


def colour(arc):
    return LUT["hex"][int(round((arc - LUT["arc_min"]) / LUT["step"]))]


C = [colour(-8.0), colour(+8.0)]                                     # an example pair; a session's pair comes from the calibration
E, SQ, GAP = G["ecc"], G["square"], G["gap"]
POS = {"UR": (E, E), "UL": (-E, E), "BL": (-E, -E), "BR": (E, -E)}
WHERE = {"UL": 0, "BR": 3, "UR": 1, "BL": 2}                         # studied: item = colour bit + 2 * sound bit
ORDER = ["UL", "BR", "UR", "BL"]
TARGET = 1                                                           # the pre-cued item: purple + clear /bi/ (it is studied upper right)
OPTS = {"UL": 3, "UR": 0, "BL": 1, "BR": 2}                          # the four options after shuffling: place -> item
LABEL = COND["constants"]["SND_LABELS"]
SOUND = ["clear /bi/", "noisy /bi/"]
BG, INK, MUTED, NEW = "#808080", "#1f2a2e", "#5f6b6f", "#0f6b5c"


def screen(ax, new=False):
    ax.set_xlim(-14.5, 14.5) if new else ax.set_xlim(-13, 13)
    ax.set_ylim(-13, 13) if new else ax.set_ylim(-11.5, 11.5)          # the new screens show label + square, which need more room
    ax.set_aspect("equal")
    ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(NEW if new else "#3a4447"); s.set_linewidth(2.2 if new else 1.0)


def square(ax, xy, fill=None, lw=0.0, ls="-"):
    ax.add_patch(Rectangle((xy[0] - SQ / 2, xy[1] - SQ / 2), SQ, SQ, facecolor=fill if fill else "none", edgecolor="white", linewidth=lw, linestyle=ls))


def caption(ax, title, sub, new=False, size=9.5):
    ax.set_title(title, fontsize=size, color=NEW if new else INK, pad=5, fontweight="bold")
    ax.text(0.5, -0.07, sub, transform=ax.transAxes, ha="center", va="top", fontsize=size - 1.2, color=INK, linespacing=1.35)


def arrow(x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10, color=MUTED, linewidth=0.9))


fig = plt.figure(figsize=(15.5, 10.2), dpi=200)
fig.patch.set_facecolor("white")
fig.text(0.035, 0.962, "Proposed GRT trial: the target is shown first, then found among shuffled options", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.937, "for discussion; not a program yet   |   positions and sizes to scale (degrees), taken from the online page's plan", fontsize=9.5, color=MUTED)

# ---------------------------------------------------------------- row 1: pre-cue (new), then the unchanged study and mask
fig.text(0.035, 0.895, "New: the target first.   Then unchanged: study and mask", fontsize=11.5, fontweight="bold", color=INK)
n1, left, right = 7, 0.035, 0.775
w1 = (right - left) / n1
top1, h1 = 0.67, 0.185
row1 = [fig.add_axes([left + i * w1 + 0.005, top1, w1 - 0.010, h1]) for i in range(n1)]
screen(row1[0], new=True)
row1[0].set_xlim(-13, 13); row1[0].set_ylim(-11.5, 11.5)
square(row1[0], (0, 0), fill=C[TARGET & 1])
row1[0].text(0, -SQ / 2 - 1.7, SOUND[TARGET >> 1] + " (once)", color="white", ha="center", va="center", fontsize=6.4, style="italic")
row1[0].text(0, SQ / 2 + 2.0, "This is the target", color="white", ha="center", va="center", fontsize=7.2)
caption(row1[0], "Pre-cue: target", "colour + sound\nduration: ?", new=True)
for ax in row1[1:]:
    screen(ax)
row1[1].text(0, 0, "+", color="white", ha="center", va="center", fontsize=14)
caption(row1[1], "Fixation", f"{T['fix_dur']:g} s")
for k, where in enumerate(ORDER):
    ax, item = row1[2 + k], WHERE[where]
    x, y = POS[where]
    square(ax, (x, y), fill=C[item & 1], lw=2.0 if item == TARGET else 0.0)
    ax.text(x, y + (SQ / 2 + 1.6) * (1 if y < 0 else -1), SOUND[item >> 1], color="white", ha="center", va="center", fontsize=6.4, style="italic")
    caption(ax, f"Study item {k + 1}", f"{T['dur']:g} s" + ("\n(this one is the target)" if item == TARGET else ""))
for where in POS:
    x, y = POS[where]
    row1[6].add_patch(Rectangle((x - SQ / 2, y - SQ / 2), SQ, SQ, facecolor="#b9b9b9", edgecolor="none", hatch="xxxxx", linewidth=0))
caption(row1[6], "Mask", f"{T['mask_dur']:g} s")
for i in range(n1 - 1):
    arrow(left + (i + 1) * w1 - 0.004, left + (i + 1) * w1 + 0.004, top1 + h1 / 2)

# ---------------------------------------------------------------- row 2: the recognition
fig.text(0.035, 0.555, "New, after the mask: find the target among the four options", fontsize=11.5, fontweight="bold", color=NEW)
n2 = 3
w2 = (right - left) / 4
top2, h2 = 0.235, 0.275
row2 = [fig.add_axes([left + i * w2 + 0.012, top2, w2 - 0.024, h2]) for i in range(n2)]
for ax in row2:
    screen(ax, new=True)
correct = [w for w, i in OPTS.items() if i == TARGET][0]

ax = row2[0]
for where, item in OPTS.items():
    x, y = POS[where]
    square(ax, (x, y - GAP / 2), fill=C[item & 1])
    ax.text(x, y + GAP / 2, LABEL[item >> 1], color="white", ha="center", va="center", fontsize=9)
caption(ax, "1  Four options", "all four items (colour + syllable label),\nshuffled to different places on every trial\nhow long they stay: ?", new=True, size=10.5)

ax = row2[1]
for where, item in OPTS.items():
    x, y = POS[where]
    square(ax, (x, y - GAP / 2), fill=C[item & 1])
    ax.text(x, y + GAP / 2, LABEL[item >> 1], color="white", ha="center", va="center", fontsize=9)
x, y = POS[correct]
ax.add_patch(FancyArrowPatch((-1.0, -1.0), (x + SQ / 2 + 0.3, y - GAP / 2 + SQ / 2 + 0.3), arrowstyle="-|>", mutation_scale=9, color="white", linewidth=1.0, linestyle=(0, (3, 2))))
caption(ax, "2  Answer", "choose the option that is the target\n(here: purple + [bi], lower left)\nhow to answer, time limit: ?", new=True, size=10.5)

ax = row2[2]
for where, item in OPTS.items():
    x, y = POS[where]
    square(ax, (x, y - GAP / 2), fill=C[item & 1])
    ax.text(x, y + GAP / 2, LABEL[item >> 1], color="white", ha="center", va="center", fontsize=9)
x, y = POS[correct]
ax.add_patch(Rectangle((x - SQ / 2 - 0.6, y - GAP / 2 - SQ / 2 - 0.6), SQ + 1.2, SQ + GAP + 1.4, facecolor="none", edgecolor="white", linewidth=3.0))
ax.text(0, 0, "Correct", color="white", ha="center", va="center", fontsize=9)
caption(ax, "3  Feedback", f"{T['feedback']:g} s, calibration and practice only\n(as in the present page)", new=True, size=10.5)
for i in range(n2 - 1):
    arrow(left + (i + 1) * w2 - 0.008, left + (i + 1) * w2 + 0.008, top2 + h2 / 2)

# ---------------------------------------------------------------- right column
x0 = 0.80
fig.text(x0, 0.895, "Given by the researcher", fontsize=11.5, fontweight="bold", color=INK)
given = ["the target (an item) is shown\n   BEFORE the study phase", "the cue is not a place", "the four items are then studied\n   as before", "at the end: the four options,\n   places shuffled; find the target"]
y = 0.865
for t in given:
    fig.text(x0, y, "-  " + t, fontsize=9.0, color=INK, va="top", linespacing=1.35)
    y -= 0.028 * (1 + t.count("\n")) + 0.008
fig.text(x0, 0.625, "Not decided yet  ( ? )", fontsize=11.5, fontweight="bold", color=NEW)
open_ = ["how long the target is shown\n   (the present cue item: " + f"{T['cue_item']:g} s)", "how long the options stay", "how the answer is given, and\n   whether there is a time limit",
         "does the start circle stay", "options on the four study corners\n   (as drawn) or on other places"]
y = 0.595
for t in open_:
    fig.text(x0, y, "-  " + t, fontsize=9.0, color=INK, va="top", linespacing=1.35)
    y -= 0.028 * (1 + t.count("\n")) + 0.008
fig.text(x0, 0.335, "To be aware of", fontsize=11.5, fontweight="bold", color="#a14a2a")
aware = ["no place has to be remembered:\n   location is neither cue nor answer", "the answer needs only the item\n   shown first; the four studied items\n   are not needed for it",
         "one of the four studied items\n   is the target itself"]
y = 0.305
for t in aware:
    fig.text(x0, y, "-  " + t, fontsize=9.0, color=INK, va="top", linespacing=1.35)
    y -= 0.028 * (1 + t.count("\n")) + 0.008

fig.text(0.035, 0.085, "Example trial: the target is the purple item with the clear /bi/. It is shown first, appears again upper right during study, and is lower left among the shuffled options.",
         fontsize=8.8, color=INK)
fig.text(0.035, 0.058, "The colours are an example pair; in a session the two colours and the two noise levels come from that participant's calibration. "
         "Unchanged numbers are those of online/grt_calib (plan version " + str(COND.get("version")) + ").", fontsize=8.8, color=INK)

out = os.path.join(HERE, "fig23_grt_target_precue_proposal.png")
fig.savefig(out, dpi=200, facecolor="white")
fig.savefig(out[:-4] + ".pdf", facecolor="white")          # the same figure as a PDF (vector)
print("wrote", out, "| target option at", correct)
