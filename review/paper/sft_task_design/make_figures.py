"""Figures of the two SFT notes in this folder (sft_task_design.tex and sft_double_change_trials.tex).

    python review/paper/sft_task_design/make_figures.py        # writes fig_*.pdf (and .png) next to this file

fig_logic          three ways two sources can be processed, and the SIC each predicts
fig_trial_types    the three kinds of probe in a set, their number, and what each is used for
fig_four_cells     the four double-change probes (HH, HL, LH, LL)
fig_sic_example    HYPOTHETICAL response times: four survivor functions and the SIC they give

The SIC curves in fig_logic are computed here from channels with exponential completion times (an illustration of the
known signatures, not data). The numbers in fig_sic_example are made up and labelled so in the figure. The counts in
fig_trial_types are read from SFT_WM_nochange_EN.py."""
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()
plan = re.search(r"plan = (\[\(0, 1\)\].*)$", SRC, re.M).group(1)
N_SAME = int(re.search(r"\[\(0, 1\)\] \* (\d+)", plan).group(1))
N_SINGLE = int(re.search(r"\(12, 13\)\] \* (\d+)", plan).group(1))
N_BLOCKS = int(re.search(r"^N_BLOCKS = (\d+)", SRC, re.M).group(1))
SETS = int(re.search(r"^SETS_PER_BLOCK = (\d+)", SRC, re.M).group(1))
N_SETS = N_BLOCKS * SETS

INK, GREY, FILL = "#1a1a1a", "#8a8a8a", "#f3f3f3"
GREEN, RED, BLUE = "#2e7d4f", "#c0392b", "#2f5f8f"
C_T, C_L, C_H = "#2a9d8f", "#3f9aa8", "#e07a3f"            # example colours: studied, low-salience change, high-salience change


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, name + "." + ext), facecolor="white", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ SIC of simple models
T = np.linspace(0.0, 2.5, 600)
RATE = {"H": 4.0, "L": 2.0}                                 # a salient change finishes sooner (rates per second; illustration)


def s_parallel_or(a, b):
    return np.exp(-(a + b) * T)


def s_parallel_and(a, b):
    return 1.0 - (1.0 - np.exp(-a * T)) * (1.0 - np.exp(-b * T))


def s_serial_or(a, b):
    return 0.5 * np.exp(-a * T) + 0.5 * np.exp(-b * T)


def s_serial_and(a, b):
    if abs(a - b) < 1e-9:
        return (1.0 + a * T) * np.exp(-a * T)
    return (b * np.exp(-a * T) - a * np.exp(-b * T)) / (b - a)


def s_coactive(a, b, k=4):                                  # counts from both channels are pooled; k counts are needed
    lam = (a + b) * T
    return sum(np.exp(-lam) * lam ** j / math.factorial(j) for j in range(k))


def sic(s):
    return (s(RATE["L"], RATE["L"]) - s(RATE["L"], RATE["H"])) - (s(RATE["H"], RATE["L"]) - s(RATE["H"], RATE["H"]))


# ------------------------------------------------------------------------------------------------ fig_logic
fig = plt.figure(figsize=(9.6, 6.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def node(x, y, text, w=0.085, h=0.07, colour=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.008", facecolor=FILL, edgecolor=colour, linewidth=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color=INK)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color="#444444"))


def mini(x, y, curve, title, note, colour):
    a = fig.add_axes([x, y, 0.20, 0.155])
    a.axhline(0, color=GREY, linewidth=0.8)
    a.plot(T, curve, color=colour, linewidth=1.8)
    m = max(0.02, float(np.max(np.abs(curve))) * 1.25)
    a.set_ylim(-m, m); a.set_xlim(0, 2.5); a.set_xticks([]); a.set_yticks([0]); a.set_yticklabels(["0"], fontsize=8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title(title, fontsize=10, color=colour, pad=3)
    a.set_xlabel("time", fontsize=8.5, labelpad=1)
    fig.text(x + 0.10, y - 0.045, note, ha="center", va="top", fontsize=9.3, color=INK, linespacing=1.2)


rows = [("Serial: one source after the other", 0.80, BLUE), ("Parallel: both sources at the same time", 0.50, GREEN), ("Coactive: the two sources are pooled first", 0.20, RED)]
for label, y, colour in rows:
    ax.text(0.03, y + 0.115, label, fontsize=11.5, color=colour, ha="left", va="center")
# serial
y = 0.80
node(0.075, y, "color", colour=BLUE); node(0.20, y, "sound", colour=BLUE); node(0.325, y, "answer", colour=BLUE)
arrow((0.12, y), (0.155, y)); arrow((0.245, y), (0.28, y))
mini(0.44, y - 0.075, sic(s_serial_or), "one change is enough (OR)", "flat at zero", BLUE)
mini(0.74, y - 0.075, sic(s_serial_and), "both must be checked (AND)", "negative, then positive\nthe two areas are equal", BLUE)
# parallel
y = 0.50
node(0.10, y + 0.045, "color", colour=GREEN); node(0.10, y - 0.045, "sound", colour=GREEN); node(0.30, y, "answer", colour=GREEN)
arrow((0.145, y + 0.045), (0.255, y + 0.012)); arrow((0.145, y - 0.045), (0.255, y - 0.012))
mini(0.44, y - 0.075, sic(s_parallel_or), "one change is enough (OR)", "positive throughout", GREEN)
mini(0.74, y - 0.075, sic(s_parallel_and), "both must be checked (AND)", "negative throughout", GREEN)
# coactive
y = 0.20
node(0.085, y + 0.045, "color", colour=RED); node(0.085, y - 0.045, "sound", colour=RED); node(0.205, y, "sum", w=0.06, colour=RED); node(0.325, y, "answer", colour=RED)
arrow((0.13, y + 0.045), (0.175, y + 0.012)); arrow((0.13, y - 0.045), (0.175, y - 0.012)); arrow((0.237, y), (0.28, y))
mini(0.44, y - 0.075, sic(s_coactive), "one pooled count", "small negative part,\nthen a larger positive part", RED)
save(fig, "fig_logic")

# ------------------------------------------------------------------------------------------------ fig_trial_types
fig = plt.figure(figsize=(9.6, 4.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
for x, t in ((0.245, "Studied item"), (0.435, "Probe"), (0.565, "Answer"), (0.69, "In a set of 16"), (0.86, "Use")):
    ax.text(x, 0.95, t, fontsize=10, color=GREY, ha="center", va="center")


def item(x, y, colour, label):
    ax.add_patch(Rectangle((x - 0.07, y - 0.085), 0.14, 0.17, facecolor=FILL, edgecolor="#555555", linewidth=0.9))
    ax.add_patch(Rectangle((x - 0.05, y - 0.03), 0.04, 0.04 * 9.6 / 4.3, facecolor=colour, edgecolor="none"))
    ax.text(x + 0.03, y + 0.012, label, fontsize=9.5, color=INK, ha="center", va="center", linespacing=1.15)


kinds = [("Same", "both features kept", GREEN, C_T, "color 1\n[C1]", "Y", f"{N_SAME}", "accuracy; the only kind\nwith the answer Y"),
         ("One changed", "color OR sound replaced", BLUE, C_L, "changed\n[C1]", "N", f"{4 * N_SINGLE}  (4 kinds x {N_SINGLE})", "check on one feature alone:\nhigh salience is rejected faster"),
         ("Both changed", "color AND sound replaced", RED, C_H, "changed\n[other]", "N", "4  (4 kinds x 1)", "the four cells HH, HL, LH, LL:\nSIC and MIC")]
for i, (name, sub, colour, pc, pl, ans, n, use) in enumerate(kinds):
    y = 0.76 - i * 0.29
    ax.text(0.03, y + 0.03, name, fontsize=12, color=colour, ha="left", va="center")
    ax.text(0.03, y - 0.04, sub, fontsize=9, color=GREY, ha="left", va="center")
    item(0.245, y, C_T, "color 1\n[C1]")
    ax.add_patch(FancyArrowPatch((0.325, y), (0.355, y), arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color="#444444"))
    item(0.435, y, pc, pl)
    ax.text(0.565, y, ans, fontsize=15, color=INK, ha="center", va="center")
    ax.text(0.69, y, n, fontsize=10.5, color=INK, ha="center", va="center")
    ax.text(0.86, y, use, fontsize=9.8, color=INK, ha="center", va="center", linespacing=1.25)
save(fig, "fig_trial_types")

# ------------------------------------------------------------------------------------------------ fig_four_cells
fig = plt.figure(figsize=(9.6, 4.9))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.36, 0.72), 0.28, 0.22, boxstyle="round,pad=0,rounding_size=0.008", facecolor="white", edgecolor="#555555", linewidth=0.9))
ax.text(0.50, 0.905, "Studied item", fontsize=10, color=GREEN, ha="center", va="center")
ax.add_patch(Rectangle((0.465, 0.79), 0.07, 0.07 * 9.6 / 4.9 * 0.55, facecolor=C_T, edgecolor="none"))
ax.text(0.50, 0.755, "color 1, syllable [C1]", fontsize=9.5, color=INK, ha="center", va="center")
ax.text(0.50, 0.66, "Probe on a double-change trial: both features are replaced", fontsize=10, color=INK, ha="center", va="center")
cells = [("HH", "high", "high", C_H, "[far]"), ("HL", "high", "low", C_H, "[near]"), ("LH", "low", "high", C_L, "[far]"), ("LL", "low", "low", C_L, "[near]")]
for i, (name, cc, ss, colour, syl) in enumerate(cells):
    x = 0.04 + i * 0.235
    ax.add_patch(FancyBboxPatch((x, 0.07), 0.215, 0.52, boxstyle="round,pad=0,rounding_size=0.008", facecolor="white", edgecolor=RED if name == "HH" else BLUE, linewidth=1.0))
    ax.text(x + 0.1075, 0.535, name, fontsize=15, color=INK, ha="center", va="center")
    ax.add_patch(Rectangle((x + 0.0725, 0.385), 0.07, 0.07 * 9.6 / 4.9 * 0.55, facecolor=colour, edgecolor="none"))
    ax.text(x + 0.1075, 0.33, f"other color, syllable {syl}", fontsize=9.3, color=INK, ha="center", va="center")
    ax.text(x + 0.1075, 0.235, f"color: {cc} salience", fontsize=10, color=INK, ha="center", va="center")
    ax.text(x + 0.1075, 0.165, f"sound: {ss} salience", fontsize=10, color=INK, ha="center", va="center")
    ax.text(x + 0.1075, 0.105, {"HH": "easiest to reject", "LL": "hardest to reject"}.get(name, "in between"), fontsize=9.3, color=GREY, ha="center", va="center")
save(fig, "fig_four_cells")

# ------------------------------------------------------------------------------------------------ fig_sic_example (hypothetical)
rng = np.random.default_rng(20261231)
n = 84                                                     # correct N responses per cell if none were lost: 84 per cell in a session
mu = {"H": math.log(0.26), "L": math.log(0.42)}            # seconds; made-up channel times
def cell(a, b):                                            # a made-up observer who stops at the first change that is found
    return 0.30 + np.minimum(rng.lognormal(mu[a], 0.45, n), rng.lognormal(mu[b], 0.45, n))
rt = {k: cell(k[0], k[1]) for k in ("HH", "HL", "LH", "LL")}
grid = np.linspace(0.3, 1.4, 500)
surv = {k: np.array([(v > t).mean() for t in grid]) for k, v in rt.items()}
sic_hat = (surv["LL"] - surv["LH"]) - (surv["HL"] - surv["HH"])
means = {k: float(v.mean()) for k, v in rt.items()}
mic = (means["LL"] - means["LH"]) - (means["HL"] - means["HH"])

fig = plt.figure(figsize=(9.6, 3.9))
a1 = fig.add_axes([0.075, 0.17, 0.40, 0.66]); a2 = fig.add_axes([0.575, 0.17, 0.40, 0.66])
style = {"HH": (RED, "-"), "HL": (BLUE, "-"), "LH": (BLUE, (0, (4, 2))), "LL": (INK, "-")}
for k in ("HH", "HL", "LH", "LL"):
    a1.step(grid, surv[k], where="post", color=style[k][0], linestyle=style[k][1], linewidth=1.5, label=f"{k}   mean {1000 * means[k]:.0f} ms")
a1.set_xlabel("time since probe onset (s)", fontsize=10); a1.set_ylabel("share of responses still to come", fontsize=10)
a1.set_title("Survivor functions of the four cells", fontsize=11, color=INK)
a1.legend(fontsize=8.8, frameon=False, loc="upper right")
a2.axhline(0, color=GREY, linewidth=0.8)
a2.step(grid, sic_hat, where="post", color=GREEN, linewidth=1.6)
a2.set_xlabel("time since probe onset (s)", fontsize=10); a2.set_ylabel("SIC(t)", fontsize=10)
a2.set_title(f"SIC;  MIC = {1000 * mic:+.0f} ms", fontsize=11, color=INK)
for a in (a1, a2):
    a.tick_params(labelsize=8.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.text(0.5, 0.955, "Hypothetical numbers, for illustration only", fontsize=10, color=GREY, ha="center", va="center")
save(fig, "fig_sic_example")
print("sets per session", N_SETS, "| per set: same", N_SAME, "single", 4 * N_SINGLE, "double 4 | per session: same", N_SAME * N_SETS, "single", 4 * N_SINGLE * N_SETS,
      "double", 4 * N_SETS, "(per cell", N_SETS, ") | example means (ms)", {k: round(1000 * v) for k, v in means.items()}, "MIC", round(1000 * mic))
