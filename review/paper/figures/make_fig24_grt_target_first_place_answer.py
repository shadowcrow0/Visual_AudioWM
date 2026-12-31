"""Figure for discussion: a PROPOSED GRT trial: the TARGET ITEM is shown before the study phase, the answer is WHERE it appeared.

    python review/paper/figures/make_fig24_grt_target_first_place_answer.py     # writes fig24_grt_target_first_place_answer.png

Nothing here is a program yet. The researcher chose this reading on 2026-12-29: before the study phase the target
(a colour + a sound) is shown; the four items then appear as before; at the end four EMPTY frames stand at the study
places (not shuffled) and the participant chooses the place where the target appeared. It is the present no-cue
program with the probe moved in front of the study phase; unchanged numbers come from online/grt_nocue/conditions.json.
What the description left open is drawn with a question mark and listed."""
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
COND = json.load(open(os.path.join(ROOT, "online", "grt_nocue", "conditions.json"), encoding="utf-8"))
T, G = COND["timing"], COND["geometry"]
LUT = json.load(open(os.path.join(ROOT, "agrt_colour_lut.json"), encoding="utf-8"))


def colour(arc):
    return LUT["hex"][int(round((arc - LUT["arc_min"]) / LUT["step"]))]


C = [colour(-8.0), colour(+8.0)]                                     # an example pair; a session's pair comes from the calibration
E, SQ = G["ecc"], G["square"]                                        # this page has no options, so no label gap
POS = {"UR": (E, E), "UL": (-E, E), "BL": (-E, -E), "BR": (E, -E)}
WHERE = {"UL": 0, "BR": 3, "UR": 1, "BL": 2}                         # studied: item = colour bit + 2 * sound bit
ORDER = ["UL", "BR", "UR", "BL"]
TARGET = 1                                                           # the pre-cued item: purple + clear /bi/ (it is studied upper right)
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
fig.text(0.035, 0.962, "Proposed GRT trial: the target is shown first, the answer is where it appeared", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.937, "for discussion; not a program yet   |   positions and sizes to scale (degrees), taken from the online no-cue page's plan", fontsize=9.5, color=MUTED)
T_PLACE = [w for w, i in WHERE.items() if i == TARGET][0]

# ---------------------------------------------------------------- row 1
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
caption(row1[0], "Target first", "colour + sound\nduration: ?", new=True)
for ax in row1[1:]:
    screen(ax)
row1[1].text(0, 0, "+", color="white", ha="center", va="center", fontsize=14)
caption(row1[1], "Fixation", f"{T['fix_dur']:g} s")
for k, where in enumerate(ORDER):
    ax, item = row1[2 + k], WHERE[where]
    x, y = POS[where]
    square(ax, (x, y), fill=C[item & 1])
    ax.text(x, y + (SQ / 2 + 1.6) * (1 if y < 0 else -1), SOUND[item >> 1], color="white", ha="center", va="center", fontsize=6.4, style="italic")
    rel = ["", "differs in colour", "differs in sound", "differs in both"][item ^ TARGET]
    caption(ax, f"Study item {k + 1}", f"{T['dur']:g} s\n" + ("= the target" if item == TARGET else rel))
for where in POS:
    x, y = POS[where]
    row1[6].add_patch(Rectangle((x - SQ / 2, y - SQ / 2), SQ, SQ, facecolor="#b9b9b9", edgecolor="none", hatch="xxxxx", linewidth=0))
caption(row1[6], "Mask", f"{T['mask_dur']:g} s")
for i in range(n1 - 1):
    arrow(left + (i + 1) * w1 - 0.004, left + (i + 1) * w1 + 0.004, top1 + h1 / 2)

# ---------------------------------------------------------------- row 2
fig.text(0.035, 0.555, "New, after the mask: four empty frames at the study places; choose where the target was", fontsize=11.5, fontweight="bold", color=NEW)
n2 = 3
w2 = (right - left) / 4
top2, h2 = 0.235, 0.275
row2 = [fig.add_axes([left + i * w2 + 0.012, top2, w2 - 0.024, h2]) for i in range(n2)]
for ax in row2:
    screen(ax, new=True)

ax = row2[0]
for where in POS:
    square(ax, POS[where], lw=1.0)
ax.text(0, 0, "Where was\nthe target?", color="white", ha="center", va="center", fontsize=9, linespacing=1.3)
caption(ax, "1  Four empty frames", "at the four study places, not shuffled;\nno colour and no sound are shown", new=True, size=10.5)

ax = row2[1]
for where in POS:
    square(ax, POS[where], lw=1.0)
x, y = POS[T_PLACE]
ax.add_patch(FancyArrowPatch((0.8, 0.8), (x - SQ / 2 - 0.4, y - SQ / 2 - 0.4), arrowstyle="-|>", mutation_scale=9, color="white", linewidth=1.0, linestyle=(0, (3, 2))))
caption(ax, "2  Answer", "choose the frame where the target appeared\n(here: upper right)\nhow to answer, time limit: ?", new=True, size=10.5)

ax = row2[2]
for where in POS:
    square(ax, POS[where], lw=1.0)
square(ax, POS[T_PLACE], lw=3.4)
ax.text(0, 0, "Correct\nThe correct corner\nis framed.", color="white", ha="center", va="center", fontsize=8.2, linespacing=1.3)
caption(ax, "3  Feedback", f"{T['feedback']:g} s, calibration and practice only\n(as in the present page)", new=True, size=10.5)
for i in range(n2 - 1):
    arrow(left + (i + 1) * w2 - 0.008, left + (i + 1) * w2 + 0.008, top2 + h2 / 2)

# what a wrong answer means
bx = left + 3 * w2 + 0.012
fig.text(bx, top2 + h2 - 0.005, "What a wrong corner means", fontsize=10.5, fontweight="bold", color=INK, va="top")
lines = [("lower right", "the item there differs in SOUND only\n-> the sound was confused"), ("upper left", "the item there differs in COLOUR only\n-> the colour was confused"),
         ("lower left", "the item there differs in BOTH\n-> both confused, or the place was lost")]
y = top2 + h2 - 0.045
for where, t in lines:
    fig.text(bx, y, where, fontsize=9.0, fontweight="bold", color=NEW, va="top")
    fig.text(bx, y - 0.022, t, fontsize=8.6, color=INK, va="top", linespacing=1.35)
    y -= 0.085

# ---------------------------------------------------------------- right column
x0 = 0.80
def listing(title, items, y, colour):
    fig.text(x0, y, title, fontsize=11.5, fontweight="bold", color=colour)
    y -= 0.030
    for t in items:
        fig.text(x0, y, "-  " + t, fontsize=9.0, color=INK, va="top", linespacing=1.35)
        y -= 0.028 * (1 + t.count("\n")) + 0.008
    return y

y = listing("Given by the researcher", ["the target (an item) is shown\n   BEFORE the study phase", "the four items are then studied\n   as before",
            "at the end: empty frames at the\n   study places, NOT shuffled", "the answer is the place where\n   the target appeared"], 0.895, INK)
y = listing("Not decided yet  ( ? )", ["how long the target is shown\n   (the present probe sound: 1 s)", "how the answer is given\n   (the present page: hold the start\n   circle, drag, let go, click)",
            f"is there a time limit\n   (the present page: {T['resp_limit']:g} s)"], y - 0.012, NEW)
listing("To be aware of", ["every studied item has to be\n   compared with the target", "ONE place has to be remembered,\n   not four item-place pairs",
        "items shown after the target\n   need no attention", "the place is still the answer:\n   left/right and up/down may differ"], y - 0.012, "#a14a2a")

fig.text(0.035, 0.085, "Example trial: the target is the purple item with the clear /bi/. It is shown first and appears upper right as the third studied item; the correct answer is the upper right frame.",
         fontsize=8.8, color=INK)
fig.text(0.035, 0.058, "The colours are an example pair; in a session the two colours and the two noise levels come from that participant's calibration. "
         "Unchanged numbers are those of online/grt_nocue (plan version " + str(COND.get("version")) + ").", fontsize=8.8, color=INK)

out = os.path.join(HERE, "fig24_grt_target_first_place_answer.png")
fig.savefig(out, dpi=200, facecolor="white")
fig.savefig(out[:-4] + ".pdf", facecolor="white")          # the same figure as a PDF (vector)
print("wrote", out, "| target place", T_PLACE, "| others:", {w: WHERE[w] ^ TARGET for w in WHERE})
