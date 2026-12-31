"""Figure for discussion: how a GRT model can say "location changes how people choose, not what they remember".

    python review/paper/figures/make_fig22_grt_location_in_decision.py     # writes fig22_grt_location_in_decision.png

Three pictures of the GRT space (colour on one axis, sound on the other; one cloud per item, two decision lines):
  A  one location type;  B  another location type, SAME clouds, the decision lines moved;
  C  what the data would need instead if location changed memory: the clouds themselves differ.
The distance between the clouds comes from the calibration target of the program (each dimension right on a share of
OVERALL_ACC ** 0.25 of the trials, GRTv3_nocue_EN.py). How far the lines move in B and how the clouds change in C are
ILLUSTRATIVE values chosen for the picture. The percentages under each picture are the model's predictions, computed
by drawing 400,000 points per cloud."""
import os
import re
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})          # PDF: the standard Times font; PNG: Times New Roman if installed, else its metric twin
import numpy as np
from matplotlib.patches import Ellipse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = open(os.path.join(ROOT, "GRTv3_nocue_EN.py"), encoding="utf-8").read()
OVERALL = float(re.search(r"^\s*OVERALL_ACC\s*=\s*([\d.]+)", SRC, re.M).group(1))
P_DIM = OVERALL ** 0.25                                             # the share of trials on which ONE dimension is right
HALF = NormalDist().inv_cdf(P_DIM)                                  # clouds at +/-HALF with unit spread give exactly that share
BLUE, PURPLE, INK, MUTED, NEW = "#7280C2", "#A273AE", "#1f2a2e", "#5f6b6f", "#0f6b5c"
rng = np.random.default_rng(20261229)
N = 400_000


def clouds(sep_x=HALF, sep_y=HALF, rho=0.0):
    """Four clouds: item = colour bit + 2 * sound bit. x = remembered colour, y = remembered sound."""
    return [dict(mx=(sep_x if i & 1 else -sep_x), my=(-sep_y if i >> 1 else sep_y), rho=rho, col=[BLUE, PURPLE][i & 1], noisy=bool(i >> 1)) for i in range(4)]


def predict(cl, bx, by):
    """Model predictions: share of trials on which the colour, the sound, and both are answered right (mean over the four items)."""
    col = snd = both = 0.0
    for c in cl:
        cov = [[1.0, c["rho"]], [c["rho"], 1.0]]
        p = rng.multivariate_normal([c["mx"], c["my"]], cov, N)
        ok_c = (p[:, 0] > bx) == (c["mx"] > 0)
        ok_s = (p[:, 1] > by) == (c["my"] > 0)
        col += ok_c.mean() / 4; snd += ok_s.mean() / 4; both += (ok_c & ok_s).mean() / 4
    return col, snd, both


def panel(ax, cl, bx, by, title, colour_title, ghost=None):
    ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.6, 4.6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#9aa5a8")
    for c in cl:
        vals, vecs = np.linalg.eigh(np.array([[1.0, c["rho"]], [c["rho"], 1.0]]))
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for k, a in ((2.0, 0.22), (1.0, 0.55)):
            ax.add_patch(Ellipse((c["mx"], c["my"]), 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=ang, facecolor=c["col"], edgecolor="none", alpha=a))
        ax.add_patch(Ellipse((c["mx"], c["my"]), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]), angle=ang, facecolor="none", edgecolor="white",
                             linewidth=1.0, linestyle=(0, (1.5, 1.5)) if c["noisy"] else "-"))
    if ghost is not None:                                           # where the lines were in picture A
        ax.plot([ghost[0], ghost[0]], [-4.6, 4.6], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.plot([-4.6, 4.6], [ghost[1], ghost[1]], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.plot([bx, bx], [-4.6, 4.6], color=INK, linewidth=2.0)
    ax.plot([-4.6, 4.6], [by, by], color=INK, linewidth=2.0)
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=colour_title, pad=8)
    ax.set_xlabel("remembered colour   (blue  ...  purple)", fontsize=9.5, color=INK, labelpad=6)
    ax.set_ylabel("remembered sound   (noisy  ...  clear)", fontsize=9.5, color=INK, labelpad=6)
    col, snd, both = predict(cl, bx, by)
    ax.text(0.5, -0.155, f"colour right {100 * col:.0f} %      sound right {100 * snd:.0f} %      both right {100 * both:.0f} %",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color=INK)
    return col, snd, both


fig = plt.figure(figsize=(15.5, 8.6), dpi=200)
fig.patch.set_facecolor("white")
fig.text(0.035, 0.955, "Where a location effect can sit in a GRT model", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.925, "each cloud = how one item is remembered on many trials;   the two dark lines = where the participant splits blue / purple and clear / noisy",
         fontsize=9.8, color=MUTED)

w, h, y0 = 0.255, 0.255 * 15.5 / 8.6, 0.335
axes = [fig.add_axes([0.065 + i * 0.315, y0, w, h]) for i in range(3)]
A = panel(axes[0], clouds(), 0.0, 0.0, "A   location type 1", INK)
B = panel(axes[1], clouds(), 0.55, -0.35, "B   location type 2: same clouds, lines moved", NEW, ghost=(0.0, 0.0))
C = panel(axes[2], clouds(sep_x=0.62 * HALF, rho=0.45), 0.0, 0.0, "C   if location changed memory: clouds differ", "#a14a2a")

notes = [
    "The memory of the four items.\nThe lines sit in the middle.",
    "The clouds are EXACTLY those of A.\nOnly the lines moved (grey dashes = where they were):\nthe person leans towards some answers.",
    "Here the clouds themselves changed:\ncloser together on colour, and tilted\n(a colour error tends to come with a sound error).",
]
for ax, t in zip(axes, notes):
    ax.text(0.5, -0.235, t, transform=ax.transAxes, ha="center", va="top", fontsize=9.4, color=INK, linespacing=1.4)

fig.text(0.035, 0.150, "How the two ideas are compared", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.035, 0.118, "Model 1  (location only changes how people choose):   ONE set of clouds for all location types  +  its own pair of lines for each location type.   That is A and B together.",
         fontsize=10, color=NEW)
fig.text(0.035, 0.090, "Model 2  (location may change memory too):   its own set of clouds AND its own lines for each location type.   That allows C.", fontsize=10, color="#a14a2a")
fig.text(0.035, 0.058, "Both are fitted to the same answers. If Model 1 describes them as well as Model 2, the extra freedom of Model 2 was not needed:"
         " the data are consistent with location acting on the choice only.", fontsize=10, color=INK)
fig.text(0.035, 0.022, f"Distance between the clouds: from the program's calibration target (each dimension right on {100 * P_DIM:.1f} % of trials, both on {100 * OVERALL ** 0.5:.0f} %). "
         "The size of the line shift in B and the change of the clouds in C are made-up values for the picture, not data.", fontsize=8.6, color=MUTED)

out = os.path.join(HERE, "fig22_grt_location_in_decision.png")
fig.savefig(out, dpi=200, facecolor="white")
fig.savefig(out[:-4] + ".pdf", facecolor="white")          # the same figure as a PDF (vector)
print("wrote", out, "| half distance", round(HALF, 3), "| A", [round(100 * v, 1) for v in A], "| B", [round(100 * v, 1) for v in B], "| C", [round(100 * v, 1) for v in C])
