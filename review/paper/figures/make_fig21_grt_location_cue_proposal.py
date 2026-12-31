"""Figure for discussion: a PROPOSED GRT trial in which only a LOCATION is cued and the four options are shown briefly.

    python review/paper/figures/make_fig21_grt_location_cue_proposal.py     # writes fig21_grt_location_cue_proposal.png

Nothing here is a program yet. The researcher described the design on 2026-12-29: cue a location, then show the four
stimuli shuffled to different positions for about 300 ms. The unchanged first part of the trial takes its numbers from
online/grt_calib/conditions.json (the online page was named as the version to build later); what the description left
open is drawn with a question mark and listed in the figure."""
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
OPTIONS_MS = 300                                                     # the researcher's value (2026-12-29), "about 300 ms"


def colour(arc):
    return LUT["hex"][int(round((arc - LUT["arc_min"]) / LUT["step"]))]


C = [colour(-8.0), colour(+8.0)]                                     # an example pair; a session's pair comes from the calibration
E, SQ, GAP = G["ecc"], G["square"], G["gap"]
POS = {"UR": (E, E), "UL": (-E, E), "BL": (-E, -E), "BR": (E, -E)}
WHERE = {"UL": 0, "BR": 3, "UR": 1, "BL": 2}                         # studied: item = colour bit + 2 * sound bit
ORDER = ["UL", "BR", "UR", "BL"]
CUED = "UR"                                                          # the cued place; the item studied there is the answer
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
fig.text(0.035, 0.962, "Proposed GRT trial: cue a location, answer with the item", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.937, "for discussion; not a program yet   |   positions and sizes to scale (degrees), taken from the online page's plan", fontsize=9.5, color=MUTED)

# ---------------------------------------------------------------- row 1: unchanged
fig.text(0.035, 0.895, "Unchanged: study and mask", fontsize=11.5, fontweight="bold", color=INK)
n1, left, right = 6, 0.035, 0.775
w1 = (right - left) / n1
top1, h1 = 0.655, 0.20
row1 = [fig.add_axes([left + i * w1 + 0.006, top1, w1 - 0.012, h1]) for i in range(n1)]
for ax in row1:
    screen(ax)
row1[0].text(0, 0, "+", color="white", ha="center", va="center", fontsize=14)
caption(row1[0], "Fixation", f"{T['fix_dur']:g} s")
for k, where in enumerate(ORDER):
    ax, item = row1[1 + k], WHERE[where]
    x, y = POS[where]
    square(ax, (x, y), fill=C[item & 1])
    ax.text(x, y + (SQ / 2 + 1.6) * (1 if y < 0 else -1), SOUND[item >> 1], color="white", ha="center", va="center", fontsize=6.6, style="italic")
    caption(ax, f"Study item {k + 1}", f"{T['dur']:g} s, at {T['start'][k]:g}-{T['start'][k] + T['dur']:g} s")
for where in POS:
    x, y = POS[where]
    row1[5].add_patch(Rectangle((x - SQ / 2, y - SQ / 2), SQ, SQ, facecolor="#b9b9b9", edgecolor="none", hatch="xxxxx", linewidth=0))
caption(row1[5], "Mask", f"{T['mask_dur']:g} s")
for i in range(n1 - 1):
    arrow(left + (i + 1) * w1 - 0.0045, left + (i + 1) * w1 + 0.0045, top1 + h1 / 2)

# ---------------------------------------------------------------- row 2: new
fig.text(0.035, 0.555, "New, after the mask: the cue is a place, the answer is an item", fontsize=11.5, fontweight="bold", color=NEW)
n2 = 4
w2 = (right - left) / n2
top2, h2 = 0.235, 0.275
row2 = [fig.add_axes([left + i * w2 + 0.012, top2, w2 - 0.024, h2]) for i in range(n2)]
for ax in row2:
    screen(ax, new=True)

ax = row2[0]                                                         # the location cue: an empty frame where one item was studied
square(ax, POS[CUED], lw=1.6)
ax.text(0, 0, "Which item\nwas here?", color="white", ha="center", va="center", fontsize=8.5, linespacing=1.3)
ax.add_patch(FancyArrowPatch((2.2, 2.2), (POS[CUED][0] - SQ / 2 - 0.4, POS[CUED][1] - SQ / 2 - 0.4), arrowstyle="-|>", mutation_scale=9, color="white", linewidth=0.9))
caption(ax, "1  Location cue", "an empty frame at one studied place;\nno colour, no sound\nduration: ?  (the present cue frame: "
        f"{T['cue_frame']:g} s)", new=True, size=10.5)

ax = row2[1]                                                         # the four options, shuffled, 300 ms
for where, item in OPTS.items():
    x, y = POS[where]
    square(ax, (x, y - GAP / 2), fill=C[item & 1])
    ax.text(x, y + GAP / 2, LABEL[item >> 1], color="white", ha="center", va="center", fontsize=9)
caption(ax, f"2  Four options, {OPTIONS_MS} ms", "all four items (colour + syllable label),\nshuffled to different places on every trial,\nthen they go off", new=True, size=10.5)

ax = row2[2]                                                         # the answer, once the options are gone: open
correct = [w for w, i in OPTS.items() if i == WHERE[CUED]][0]
for where in POS:
    x, y = POS[where]
    ax.add_patch(Rectangle((x - SQ / 2, y - GAP / 2 - SQ / 2), SQ, SQ + GAP, facecolor="none", edgecolor="white", linewidth=0.9, linestyle=(0, (3, 3))))
ax.text(0, 0, "?", color="white", ha="center", va="center", fontsize=26, fontweight="bold")
x, y = POS[correct]
ax.add_patch(FancyArrowPatch((-1.3, -1.3), (x + SQ / 2 + 0.3, y + SQ / 2 + 0.6), arrowstyle="-|>", mutation_scale=9, color="white", linewidth=1.0, linestyle=(0, (3, 2))))
caption(ax, "3  Answer", "choose the item that was at the cued place\n(here: purple + [bi], which was shown lower left)\nwhat is on the screen now, and how to answer: ?", new=True, size=10.5)

ax = row2[3]                                                         # feedback, as now
for where in POS:
    x, y = POS[where]
    ax.add_patch(Rectangle((x - SQ / 2, y - GAP / 2 - SQ / 2), SQ, SQ + GAP, facecolor="none", edgecolor="white", linewidth=0.9, linestyle=(0, (3, 3))))
x, y = POS[correct]
ax.add_patch(Rectangle((x - SQ / 2 - 0.5, y - GAP / 2 - SQ / 2 - 0.5), SQ + 1.0, SQ + GAP + 1.0, facecolor="none", edgecolor="white", linewidth=3.0))
ax.text(0, 0, "Correct", color="white", ha="center", va="center", fontsize=9)
caption(ax, "4  Feedback", f"{T['feedback']:g} s, calibration and practice only\n(as in the present page)", new=True, size=10.5)
for i in range(n2 - 1):
    arrow(left + (i + 1) * w2 - 0.008, left + (i + 1) * w2 + 0.008, top2 + h2 / 2)

# ---------------------------------------------------------------- right column: what is decided, what is open
x0 = 0.80
fig.text(x0, 0.895, "Given by the researcher", fontsize=11.5, fontweight="bold", color=INK)
given = ["the cue is a place, not an item", "all four items are shown as options", "the options go to shuffled places", f"the options are shown for about {OPTIONS_MS} ms",
         "the study phase stays as it is"]
for i, t in enumerate(given):
    fig.text(x0, 0.862 - i * 0.030, "-  " + t, fontsize=9.0, color=INK)
fig.text(x0, 0.665, "Not decided yet  ( ? )", fontsize=11.5, fontweight="bold", color=NEW)
open_ = ["how long the location cue stays", "what is on the screen after the\n   options go off", "how the answer is given then\n   (click the place of the chosen option?)",
         f"is there a time limit\n   (the present page: {T['resp_limit']:g} s)", "does the start circle stay\n   (hold, then move)", "options on the four study corners\n   (as drawn) or on other places"]
y = 0.632
for t in open_:
    fig.text(x0, y, "-  " + t, fontsize=9.0, color=INK, va="top", linespacing=1.35)
    y -= 0.030 * (1 + t.count("\n")) + 0.008

fig.text(0.035, 0.085, "Example trial: the purple item with the clear /bi/ was studied upper right; that place is cued; among the shuffled options the same item is lower left.",
         fontsize=8.8, color=INK)
fig.text(0.035, 0.058, "The colours are an example pair; in a session the two colours and the two noise levels come from that participant's calibration. "
         "Unchanged numbers are those of online/grt_calib (plan version " + str(COND.get("version")) + ").", fontsize=8.8, color=INK)

out = os.path.join(HERE, "fig21_grt_location_cue_proposal.png")
fig.savefig(out, dpi=200, facecolor="white")
fig.savefig(out[:-4] + ".pdf", facecolor="white")          # the same figure as a PDF (vector)
print("wrote", out, "| correct option at", correct, "| timing", T)
