"""Two figures of the SFT task in the style of the researcher's retro-cue figures (screens staggered along a diagonal
time arrow, serif type): the study phase and the test phase.

    python review/paper/figures/make_fig25_sft_task_phases.py
    -> sft_fig_a_study_phase.pdf / .png   and   sft_fig_b_test_phase.pdf / .png   next to this file

Durations, the response window, the noise level and the number of probes of each type are read from the lab program
SFT_WM_nochange_EN.py (regular expressions on its text; the script is not run). The screens are schematic: a light
background as in the retro-cue figures (the program's window is black), example colours, positions not to scale."""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()


def num(pattern):
    m = re.search(pattern, SRC, re.M)
    assert m, pattern
    return float(m.group(1))


FIX = num(r"present\(fix\.draw, ([\d.]+)\)")
STUDY = num(r"present\(patch_l\.draw, ([\d.]+)\)")
SOUND = num(r"present\(None, ([\d.]+), play=s1\)")
PROBE = num(r"while clock\.getTime\(\) < ([\d.]+):")
WINDOW = num(r"^RESP_WINDOW = ([\d.]+)")
SNR = num(r"^SND_SNR_DB = ([\d.]+)")
plan = re.search(r"plan = (\[\(0, 1\)\].*)$", SRC, re.M).group(1)
N_SAME = int(re.search(r"\[\(0, 1\)\] \* (\d+)", plan).group(1))
N_SINGLE = int(re.search(r"\(12, 13\)\] \* (\d+)", plan).group(1))
N_DOUBLE = 1
N_SET = N_SAME + 4 * N_SINGLE + 4 * N_DOUBLE
assert N_SET == int(num(r"^PROBES_PER_SET = (\d+)"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "pdf.use14corefonts": True})          # PDF: the standard Times font; PNG: Times New Roman if installed, else its metric twin
serif = "Times New Roman / Times"
BLUE, GREEN, INK, GREY, FILL = "#2f5f8f", "#2e7d4f", "#1a1a1a", "#8a8a8a", "#f3f3f3"
C1, C2, C1_NEAR = "#2a9d8f", "#e07a3f", "#3f9aa8"          # example colours only
W, H = 0.185, 0.135                                          # a screen, in figure fractions


def canvas(title, colour):
    fig = plt.figure(figsize=(10.8, 11.0), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyArrowPatch((0.235, 0.94), (0.775, 0.20), arrowstyle="-|>", mutation_scale=38, linewidth=3.6, color=INK, zorder=1))
    ax.text(0.79, 0.175, "time", fontsize=19, color=INK, ha="left", va="center")
    ax.text(0.965, 0.935, title, fontsize=23, color=colour, ha="right", va="center")
    return fig, ax


def screen(ax, x, y, title, caption, colour):
    """A screen with its lower left corner at (x, y); returns a function that places things inside it in 0..1 units."""
    ax.add_patch(Rectangle((x, y), W, H, facecolor=FILL, edgecolor=colour, linewidth=2.2, zorder=3))
    ax.text(x + W / 2, y + H + 0.008, title, fontsize=17, color=colour, ha="center", va="bottom", zorder=4)
    ax.text(x + W / 2, y - 0.008, caption, fontsize=13.5, color=INK, ha="center", va="top", linespacing=1.25, zorder=4)
    return lambda u, v: (x + u * W, y + v * H)


def square(ax, at, colour, size=0.17):
    w, h = size * W * (H / W) * (10.8 / 11.0) ** 0 * 1.0, size * H        # a square on the page: equal width and height in inches
    w = size * H * 11.0 / 10.8
    ax.add_patch(Rectangle((at[0] - w / 2, at[1] - h / 2), w, h, facecolor=colour, edgecolor="none", zorder=5))


def footnote(ax, lines):
    for i, t in enumerate(lines):
        ax.text(0.03, 0.090 - i * 0.030, t, fontsize=13.5, color=GREY, ha="left", va="center")


# ------------------------------------------------------------------------------------------------ A: the study phase
fig, ax = canvas("Study phase", BLUE)
p = screen(ax, 0.065, 0.715, f"Fixation ({FIX:g} s)", "", BLUE)
ax.text(*p(0.5, 0.5), "+", fontsize=24, color=INK, ha="center", va="center", zorder=5)
p = screen(ax, 0.44, 0.76, f"Study 1 ({STUDY:g} s)", "color 1\nleft of center", BLUE)
square(ax, p(0.30, 0.5), C1)
p = screen(ax, 0.27, 0.43, f"Study 2 ({STUDY:g} s)", "color 2\nright of center", BLUE)
square(ax, p(0.70, 0.5), C2)
p = screen(ax, 0.65, 0.48, f"Study 3 ({SOUND:g} s)", "sound [C1] + noise", BLUE)
ax.text(*p(0.5, 0.5), "sound 1\n(no picture)", fontsize=14, linespacing=1.3, color=GREY, ha="center", va="center", style="italic", zorder=5)
p = screen(ax, 0.48, 0.175, f"Study 4 ({SOUND:g} s)", "sound [C2] + noise", BLUE)
ax.text(*p(0.5, 0.5), "sound 2\n(no picture)", fontsize=14, linespacing=1.3, color=GREY, ha="center", va="center", style="italic", zorder=5)
footnote(ax, ["C = consonant. [C1] and [C2] are two spoken syllables with different consonants.",
              f"Every sound is mixed with speech-shaped noise ({SNR:g} dB signal-to-noise ratio).",
              "The two colors and the two syllables change from set to set."])
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "sft_fig_a_study_phase." + ext), facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------------------------------------ B: the test phase
fig, ax = canvas("Test phase", GREEN)
p = screen(ax, 0.065, 0.715, f"Fixation ({FIX:g} s)", "", GREEN)
ax.text(*p(0.5, 0.5), "+", fontsize=24, color=INK, ha="center", va="center", zorder=5)
p = screen(ax, 0.44, 0.76, f"Probe ({PROBE:g} s)", "one color at center\n+ one syllable, together", GREEN)
square(ax, p(0.5, 0.60), C1_NEAR)
ax.text(*p(0.5, 0.20), "color + sound", fontsize=13.5, color=INK, ha="center", va="center", zorder=5)
p = screen(ax, 0.27, 0.43, "Response", f"Y = both were studied\nN = at least one is different\nup to {WINDOW:g} s from probe onset", GREEN)
for u, k in ((0.32, "Y"), (0.68, "N")):
    cx, cy = p(u, 0.5)
    ax.add_patch(Rectangle((cx - 0.026, cy - 0.026 * 10.8 / 11.0), 0.052, 0.052 * 10.8 / 11.0, facecolor="white", edgecolor=INK, linewidth=1.4, zorder=5))
    ax.text(cx, cy, k, fontsize=17, color=INK, ha="center", va="center", zorder=6)

# the 16 probes of one set, as a 3 x 3 table inside a fourth "screen"
x0, y0 = 0.725, 0.445
p = screen(ax, x0, y0, f"{N_SET} probes per set", "number of probes of each kind\nafter one study phase, in random order", GREEN)
counts = [[N_SAME, N_SINGLE, N_SINGLE], [N_SINGLE, N_DOUBLE, N_DOUBLE], [N_SINGLE, N_DOUBLE, N_DOUBLE]]      # rows: sound same / low salience / high salience
cols, rows = ["same", "low", "high"], ["same", "low", "high"]
gx, gy, gw, gh = 0.40, 0.06, 0.19, 0.22                        # the table inside the screen, in screen units
for j, c in enumerate(cols):
    ax.text(*p(gx + (j + 0.5) * gw, gy + 3 * gh + 0.07), c, fontsize=10.5, color=INK, ha="center", va="center", zorder=6)
for i, r in enumerate(rows):
    ax.text(*p(gx - 0.04, gy + (2 - i + 0.5) * gh), r, fontsize=10.5, color=INK, ha="right", va="center", zorder=6)
    for j in range(3):
        a, b = p(gx + j * gw, gy + (2 - i) * gh)
        ax.add_patch(Rectangle((a, b), gw * W, gh * H, facecolor="white" if (i, j) != (0, 0) else "#dcefe3", edgecolor=GREEN, linewidth=0.9, zorder=5))
        ax.text(a + gw * W / 2, b + gh * H / 2, str(counts[i][j]), fontsize=13, color=INK, ha="center", va="center", zorder=6)
ax.text(*p(gx + 1.5 * gw, 0.93), "color change", fontsize=10.5, color=GREEN, ha="center", va="center", zorder=6)
ax.text(*p(0.06, gy + 1.5 * gh), "sound change", fontsize=10.5, color=GREEN, ha="center", va="center", rotation=90, zorder=6)

# the loop back: 16 probes follow one study phase
ax.add_patch(FancyArrowPatch((0.27 - 0.006, 0.43 + H / 2), (0.065 + W / 2, 0.715 - 0.012), connectionstyle="arc3,rad=-0.30", arrowstyle="-|>",
                             mutation_scale=16, linewidth=1.3, color=GREEN, linestyle=(0, (4, 3)), zorder=2))
ax.text(0.035, 0.575, f"next probe\n({N_SET} in a row)", fontsize=12.5, color=GREEN, ha="left", va="center", linespacing=1.2)
footnote(ax, ["A probe takes its color and its syllable from one studied item; each is kept or replaced.",
              "Low / high = salience of the change: that participant's own two levels, set by the calibration.",
              "Same + same is the only kind with the answer Y. No feedback in the main task."])
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "sft_fig_b_test_phase." + ext), facecolor="white")
plt.close(fig)
print("font:", serif, "| fixation", FIX, "study", STUDY, "sound", SOUND, "probe", PROBE, "window", WINDOW, "SNR", SNR, "| probes", N_SAME, N_SINGLE, N_DOUBLE, "=", N_SET)
