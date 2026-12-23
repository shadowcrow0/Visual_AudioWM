"""fig19_sft_procedure.png: the SFT session, one study set, and the 16 probes of a set.

Every number is read from or cited against SFT_WM_nochange_EN.py (the lab script):
    durations      :126-132 (study), :141-160 (probe), :169 (feedback)  -- literals inside the functions, repeated here
    trial counts   the constants at :37-47, read with ast below
    probe mix      :414 (set_probes)
Run from the repository root:  python review/paper/figures/make_fig19_sft_procedure.py
"""
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
K = {}
for node in ast.parse(open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        try:
            K[node.targets[0].id] = eval(compile(ast.Expression(node.value), "", "eval"), {})
        except Exception:
            pass
LEVELS = 6                                                    # adaptive_vawm_EN.py:109-110, six levels per dimension
n_diff = LEVELS * K["N_PER_LEVEL"]
n_match = int(round(n_diff * K["P_MATCH"] / (1 - K["P_MATCH"])))   # SFT_WM_nochange_EN.py:304
n_calib = n_diff + n_match + K["N_FILLER"]
n_sets = K["N_BLOCKS"] * K["SETS_PER_BLOCK"]

GREY, BLUE, ORANGE, GREEN, RED = "#d9d9d9", "#9ecae1", "#fdd0a2", "#c7e9c0", "#fcbba1"
fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), gridspec_kw=dict(height_ratios=[1.0, 1.25, 1.5]))


def box(ax, x, w, label, colour, y=0.0, h=1.0, size=9):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=colour, edgecolor="black", linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)


# A: the session
ax = axes[0]
parts = [(f"Colour calibration\n{K['N_WARMUP']} warm-up (feedback)\n+ {n_calib} trials", BLUE, 3),
         ("fit\n~1 min", GREY, 0.8),
         (f"Sound calibration\n{K['N_WARMUP']} warm-up (feedback)\n+ {n_calib} trials", ORANGE, 3),
         ("fit\n~1 min", GREY, 0.8),
         (f"Practice\n{K['N_PRACTICE_SETS']} sets x {K['PROBES_PER_SET']} probes\n(feedback)", GREEN, 2.2),
         (f"Main task\n{K['N_BLOCKS']} blocks x {K['SETS_PER_BLOCK']} sets x {K['PROBES_PER_SET']} probes"
          f" = {n_sets * K['PROBES_PER_SET']} probes\n(no feedback)", GREEN, 5.2)]
x = 0.0
for label, colour, w in parts:
    box(ax, x, w, label, colour)
    x += w
ax.set_xlim(0, x); ax.set_ylim(-0.05, 1.05); ax.axis("off")
ax.set_title("A. Session (box widths are not to scale)", loc="left", fontsize=11)

# B: one study set and its probes, time in seconds
ax = axes[1]
study = [(0.3, "+", GREY), (1.0, "colour 1\n(left)", BLUE), (1.0, "colour 2\n(right)", BLUE),
         (1.0, "sound 1", ORANGE), (1.0, "sound 2", ORANGE)]
x = 0.0
for w, label, colour in study:
    box(ax, x, w, label, colour)
    x += w
t_study = x
ax.annotate("", xy=(0, 1.18), xytext=(t_study, 1.18), arrowprops=dict(arrowstyle="<->"))
ax.text(t_study / 2, 1.25, f"study: {t_study:.1f} s", ha="center", fontsize=9)
x += 0.25
p0 = x
box(ax, x, 0.3, "+", GREY); x += 0.3
box(ax, x, 1.0, "probe:\ncolour (centre)\n+ sound", GREEN)
ax.add_patch(Rectangle((x, -0.42), K["RESP_WINDOW"], 0.3, facecolor="white", edgecolor="black", hatch="//", linewidth=0.8))
ax.text(x + K["RESP_WINDOW"] / 2, -0.62, f"Y / N accepted from probe onset, up to {K['RESP_WINDOW']:.0f} s", ha="center", fontsize=9)
x += 1.0
box(ax, x, 2.0, "blank until a key\n(or the window ends)", "white")
x += 2.0
ax.annotate("", xy=(p0, 1.18), xytext=(x, 1.18), arrowprops=dict(arrowstyle="<->"))
ax.text((p0 + x) / 2, 1.25, f"one probe; main task: x {K['PROBES_PER_SET']} per study, calibration: x 1", ha="center", fontsize=9)
for t in (0, 0.3, 1.3, 2.3, 3.3, 4.3):
    ax.text(t, -0.12, f"{t:g}", ha="center", va="top", fontsize=8)
ax.text(0, -0.3, "s", ha="center", va="top", fontsize=8)
ax.set_xlim(-0.1, x + 0.1); ax.set_ylim(-0.8, 1.45); ax.axis("off")
ax.set_title("B. One study set and one probe (widths = durations)", loc="left", fontsize=11)

# C: the 16 probes of a set
ax = axes[2]
cells = [("AA", 4, "same\n(both studied)", GREEN),
         ("HA", 2, "", BLUE), ("LA", 2, "", BLUE), ("AH", 2, "", BLUE), ("AL", 2, "", BLUE),
         ("HH", 1, "", RED), ("LH", 1, "", RED), ("HL", 1, "", RED), ("LL", 1, "", RED)]
names = [c[0] for c in cells]
bars = ax.bar(names, [c[1] for c in cells], color=[c[3] for c in cells], edgecolor="black", linewidth=0.8)
for b, (_, n, _, _) in zip(bars, cells):
    ax.text(b.get_x() + b.get_width() / 2, n + 0.08, f"{n}/16", ha="center", fontsize=9)
ax.set_ylim(0, 5.2); ax.set_yticks(range(0, 5))
ax.set_ylabel(f"probes per set of {K['PROBES_PER_SET']}")
ax.set_xlabel("probe type (A = the studied feature, H / L = a foil at the participant's high / low salience level)")
ax.text(0, 4.75, "answer Y", ha="center", fontsize=9)
ax.text(2.5, 2.75, "one feature changed: answer N", ha="center", fontsize=9)
ax.text(6.5, 1.75, f"both changed: answer N\n(SIC cells, {n_sets} per cell per session)", ha="center", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("C. Probe types within a set (Houpt et al., 2014, Table 3, one target level)", loc="left", fontsize=11)

fig.tight_layout()
out = os.path.join(HERE, "fig19_sft_procedure.png")
fig.savefig(out, dpi=200)
print(out, dict(n_calib=n_calib, n_diff=n_diff, n_match=n_match, n_filler=K["N_FILLER"], warmup=K["N_WARMUP"],
                practice_probes=K["N_PRACTICE_SETS"] * K["PROBES_PER_SET"], main_probes=n_sets * K["PROBES_PER_SET"], per_cell=n_sets))
