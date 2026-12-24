"""procedure.png: the screens of one trial, grt_calib (with a cue) above grt_nocue (no cue) below.

The panels are SCREENSHOTS of the two pages in headless Chromium, taken by the browser driver:
    node online/grt_calib_browser_test.js a.csv "maxtrials=1&speed=6&skipcheck=1&order_seed=5" '{"seed":9,"rt":200}' <dir>/orig
    node online/grt_calib_browser_test.js b.csv "maxtrials=3&speed=6&skipcheck=1&order_seed=5" '{"seed":9,"rt":200}' <dir>/nocue --dir=grt_nocue
    python online/grt_nocue/make_procedure_figure.py <dir>/orig <dir>/nocue
The pointer is not in a headless screenshot. Figure text in English.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

orig, nocue = sys.argv[1], sys.argv[2]
rows = [("grt_calib / GRTv3_ada_EN.py: with a cue", orig,
         [("adapt_col_2_study_last", "study: 4 items, 1 s each\n(here the last one)"), ("adapt_col_4_cue_frame", "empty cue frame, 1 s\n+ start circle: press and hold"),
          ("adapt_col_4b_start_circle_held", "cue item in the frame, 1 s\n(colour + sound)"), ("adapt_col_6_options", "four options, reshuffled:\nclick the one that matches")]),
        ("grt_nocue / GRTv3_nocue_EN.py: no cue", nocue,
         [("adapt_col_2_study_last", "study: 4 items, 1 s each\n(here the last one)"), ("adapt_col_4_cue_frame", "start circle:\npress and hold"),
          ("adapt_col_6_options", "probe on the centre (colour + sound)\n+ four empty frames: click the corner\nwhere this item was studied"),
          ("adapt_col_7_feedback", "feedback (calibration, practice):\nthe correct corner(s) framed")])]
fig, axes = plt.subplots(2, 4, figsize=(15, 6.0))
for r, (title, d, panels) in enumerate(rows):
    for c, (name, label) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(mpimg.imread(os.path.join(d, name + ".png")))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(label, fontsize=9)
        if c == 0:
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        else:
            ax.set_title(f"{c + 1}", loc="left", fontsize=9, color="#555555")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procedure.png")
fig.savefig(out, dpi=150)
print(out)
