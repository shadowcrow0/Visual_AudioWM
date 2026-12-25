# -*- coding: utf-8 -*-
"""答案。練習之前不要看。  (Reference solutions: one small edit per exercise, used only by tests/test_practice.py to
prove that every exercise can be done and that its check accepts a correct answer.)

Each function takes the text of the file and returns the edited text. They are applied in the order of ORDER."""


def rep(src, old, new, count=1):
    assert src.count(old) == count, (old[:60], src.count(old), count)
    return src.replace(old, new)


def S01(s):
    s = rep(s, "SFT_WM_nochange.py: the readable", "SFT_WM_nochange_EN.py: the readable")
    s = rep(s, "python SFT_WM_nochange.py --robot             robot", "python SFT_WM_nochange_EN.py --robot          robot")
    return rep(s, "python SFT_WM_nochange.py --robot --quick ", "python SFT_WM_nochange_EN.py --robot --quick")


def S02(s):
    return rep(s, " (sister script: SFT_WM_change.py).", " (the variant in which they change is in archive/).")


def S03(s):
    return rep(s, "(adaptive_vawm.analyze_vawm can read it)", "(adaptive_vawm_EN.analyze_vawm can read it)")


def S04(s):
    return rep(s, "followed by 9 probes).", "followed by the PROBES_PER_SET = 16 probes).")


def S05(s):
    return rep(s, "shared by the warm-up and the 72 real trials,", "shared by the warm-up and the real trials (48 with the present settings),")


def S06(s):
    bar = "# " + "═" * 80
    titles = ["settings", "imports and the sound table", "screen functions: one set for a real session, one for the robot",
              "calibration", "one study set of the main task", "the 18 probe types and the 16 probes of a set", "the session, in running order"]
    assert s.count(bar + "\n" + bar + "\n") == 7
    for t in titles:
        s = s.replace(bar + "\n" + bar + "\n", bar + "\n# " + t + "\n" + bar + "\n", 1)
    return s


def S07(s):
    s = rep(s, "RT_MIN, RT_MAX = 0.15, 3.0\n", "RT_MIN, RT_MAX = 0.15, 3.0   # seconds: only answers this fast or slow enter the calibration fit\n")
    return rep(s, "RESP_WINDOW = 3.0\n", "RESP_WINDOW = 3.0            # seconds from probe onset in which an answer is accepted\n")


def S08(s):
    s = rep(s, "N_PER_LEVEL = 5\n", "N_PER_LEVEL = 5              # calibration: \"different\" trials at each of the 6 levels\n")
    s = rep(s, "P_MATCH = 1 / 4\n", "P_MATCH = 1 / 4              # calibration: share of \"same\" trials among same + different\n")
    return rep(s, "N_FILLER = 8\n", "N_FILLER = 8                 # calibration: trials in which the OTHER dimension is changed (not fitted)\n")


def S09(s):
    return rep(s, "    from scipy.stats import norm\n", "")


def S10(s):
    s = rep(s, "RESP_WINDOW = 3.0 ", "FIX_DUR = 0.3                # seconds the fixation cross is shown\nRESP_WINDOW = 3.0 ")
    return rep(s, "present(fix.draw, 0.3)", "present(fix.draw, FIX_DUR)", 2)


def S11(s):
    s = rep(s, "FIX_DUR = 0.3 ", "STUDY_DUR = 1.0              # seconds each studied colour or sound is presented\nFIX_DUR = 0.3 ")
    s = rep(s, "present(patch_l.draw, 1.0)", "present(patch_l.draw, STUDY_DUR)")
    s = rep(s, "present(patch_r.draw, 1.0)", "present(patch_r.draw, STUDY_DUR)")
    s = rep(s, "present(None, 1.0, play=s1)", "present(None, STUDY_DUR, play=s1)")
    return rep(s, "present(None, 1.0, play=s2)", "present(None, STUDY_DUR, play=s2)")


def S12(s):
    s = rep(s, "FIX_DUR = 0.3 ", "PROBE_DUR = 1.0              # seconds the probe colour stays on\nFIX_DUR = 0.3 ")
    return rep(s, "while clock.getTime() < 1.0:", "while clock.getTime() < PROBE_DUR:")


def S13(s):
    s = rep(s, "FIX_DUR = 0.3 ", "FEEDBACK_DUR = 0.8           # seconds a feedback word stays on\nFIX_DUR = 0.3 ")
    return rep(s, "present(msg.draw, 0.8)", "present(msg.draw, FEEDBACK_DUR)")


def S14(s):
    s = rep(s, "FIX_DUR = 0.3 ", "PATCH_SIZE = 100             # pixels, side of a colour square\nFIX_DUR = 0.3 ")
    return rep(s, "width=100, height=100", "width=PATCH_SIZE, height=PATCH_SIZE", 3)


def S15(s):
    return rep(s, "    c = [int(rng.choice(p)) for p in plan]\n",
               "    assert len(plan) == PROBES_PER_SET, \"set_probes: the list and PROBES_PER_SET disagree\"\n    c = [int(rng.choice(p)) for p in plan]\n")


def S16(s):
    old = ("        patch_l.fillColor = c1\n        present(patch_l.draw, STUDY_DUR)\n        patch_r.fillColor = c2\n"
           "        present(patch_r.draw, STUDY_DUR)\n        present(None, STUDY_DUR, play=s1)\n        present(None, STUDY_DUR, play=s2)\n")
    new = ("        for patch, colour in [(patch_l, c1), (patch_r, c2)]:\n            patch.fillColor = colour\n"
           "            present(patch.draw, STUDY_DUR)\n        for sound_path in [s1, s2]:\n            present(None, STUDY_DUR, play=sound_path)\n")
    return rep(s, old, new)


def S17(s):
    s = rep(s, "def snd_path(wav, *tag):",
            "def score_key(key, answer_same):\n    \"\"\"Is the key right? No key -> None; right -> 1; wrong -> 0.\"\"\"\n    if key is None:\n        return None\n"
            "    return int(key == (\"y\" if answer_same else \"n\"))\n\n\ndef snd_path(wav, *tag):")
    s = rep(s, "    correct = None if key is None else int(key == (\"y\" if answer_same else \"n\"))\n", "    correct = score_key(key, answer_same)\n")
    return rep(s, "            correct = None if key is None else int(key == (\"y\" if name == \"AA\" else \"n\"))\n",
               "            correct = score_key(key, name == \"AA\")\n")


def S18(s):
    s = rep(s, "def snd_path(wav, *tag):",
            "def feedback_text(key, correct):\n    \"\"\"The word shown after an answer during practice.\"\"\"\n"
            "    return \"No response\" if key is None else (\"Correct\" if correct else \"Wrong\")\n\n\ndef snd_path(wav, *tag):")
    s = rep(s, "        feedback(\"No response\" if row[\"key\"] is None else (\"Correct\" if row[\"correct\"] else \"Wrong\"))\n",
            "        feedback(feedback_text(row[\"key\"], row[\"correct\"]))\n")
    return rep(s, "                feedback(\"No response\" if key is None else (\"Correct\" if correct else \"Wrong\"))\n",
               "                feedback(feedback_text(key, correct))\n")


def S19(s):
    s = rep(s, "    def study(c1, c2, s1, s2):\n        \"\"\"Study phase", "    def study(c1, c2, snd1, snd2):\n        \"\"\"Study phase")
    s = rep(s, "        for sound_path in [s1, s2]:\n", "        for sound_path in [snd1, snd2]:\n")
    return rep(s, "    def study(c1, c2, s1, s2):\n        pass\n", "    def study(c1, c2, snd1, snd2):\n        pass\n")


def S20(s):
    s = rep(s, "colour = calibrate(\"colour\", calib_rows)\naudio = calibrate(\"audio\", calib_rows)\n",
            "calib_colour = calibrate(\"colour\", calib_rows)\ncalib_audio = calibrate(\"audio\", calib_rows)\n")
    return rep(s, "             colour=colour, audio=audio)\n", "             colour=calib_colour, audio=calib_audio)\n")


def S21(s):
    old_start = "            row = dict(participant=SUBJ, block=block, set=s, probe=p, condition=cond, cond_name=name,\n"
    i = s.index(old_start)
    j = s.index("            row[\"ResponseBox.keys\"] = key\n")
    new = ("            # A / H / L of the probe's colour and sound, read off the stimulus column: cond_name's letter order is not one rule (DECISIONS 37)\n"
           "            col_level = col_key[7] if col_key[7] in \"HL\" else \"A\"\n"
           "            snd_level = snd_key[7] if snd_key[7] in \"HL\" else \"A\"\n"
           "            row = dict(participant=SUBJ, block=block, set=s, probe=p, condition=cond, cond_name=name,\n"
           "                       targetCol=probe_col, targetAud=probe_snd, correct=correct,\n"
           "                       col_level=col_level, snd_level=snd_level)\n")
    return s[:i] + new + s[j:]


def S22(s):
    s = rep(s, "def calibrate(dim, log_rows):\n", "def calibrate(dim, log_rows):\n    \"\"\"One calibration block (dim = 'colour' or 'audio'): instructions, warm-up, the real trials, the fit. Returns the result dict with high / low.\"\"\"\n")
    s = rep(s, "def run_sets(n_sets, block, calib, rows, with_feedback):\n", "def run_sets(n_sets, block, calib, rows, with_feedback):\n    \"\"\"Run n_sets sets of the main task (study once, then the probes); every probe is appended to rows and saved.\"\"\"\n")
    s = rep(s, "def make_study_set(calib):\n", "def make_study_set(calib):\n    \"\"\"Draw one set: two targets and, for each, the H and L colour and the H and L foil sound of this participant.\"\"\"\n")
    return rep(s, "    def present(draw, secs, play=None):\n", "    def present(draw, secs, play=None):\n        \"\"\"Call draw() on every frame for secs seconds; with play, that sound file starts at the beginning.\"\"\"\n")


def S23(s):
    return rep(s, "\nif not ROBOT:\n    from psychopy import core", "\n# Two sets of functions with the SAME names follow: the first draws on the screen, the second (robot) only prints.\nif not ROBOT:\n    from psychopy import core")


def S24(s):
    old = ("    easiest = levels[-1]\n    warmup_plan = [(None, \"T\"), (easiest, \"T\")] * (N_WARMUP // 2)\n"
           "    plan = [(x, \"T\") for x in levels for _ in range(N_PER_LEVEL)]\n"
           "    plan += [(None, \"T\")] * int(round(len(plan) * P_MATCH / (1 - P_MATCH)))\n"
           "    plan += [(rng.choice(levels + [None]), lev) for lev in [\"H\", \"L\"] * (N_FILLER // 2)]\n"
           "    plan = [(None if x is None else float(x), o) for x, o in plan]\n    rng.shuffle(plan)\n")
    body = old.replace("    rng.shuffle(plan)\n", "    rng.shuffle(plan)\n    return warmup_plan, plan\n")
    s = rep(s, old, "    warmup_plan, plan = calib_plan(levels)\n")
    return rep(s, "def calibrate(dim, log_rows):\n", "def calib_plan(levels):\n    \"\"\"The trials of one calibration block: (warm-up list, shuffled real list) of (x or None, other).\"\"\"\n" + body + "\n\ndef calibrate(dim, log_rows):\n")


def S25(s):
    a = s.index("    use = [r for r in log_rows if r[\"dim\"] == dim")
    b = s.index("    if not ROBOT and not in_range:\n")
    block = s[a:b]
    fn = ("def fit_calibration(dim, levels, log_rows):\n    \"\"\"Fit the finished trials of one dimension and return the result dict (high, low, in_range, ...).\"\"\"\n"
          + block + "    return out\n\n\n")
    s = s[:a] + "    out = fit_calibration(dim, levels, log_rows)\n    in_range = out[\"in_range\"]\n" + s[b:]
    return rep(s, "def calibrate(dim, log_rows):\n", fn + "def calibrate(dim, log_rows):\n")


def S27(s):
    old = ("    def show(text):\n        print(\"[screen]\", text.split(\"\\n\")[0])\n\n    def record(row):\n        pass\n\n"
           "    def study(c1, c2, snd1, snd2):\n        pass\n\n")
    new = ("    class RobotScreen:\n        \"\"\"A screen that opens no window: it prints the first line of each page and does nothing else.\"\"\"\n\n"
           "        def show(self, text):\n            print(\"[screen]\", text.split(\"\\n\")[0])\n\n        def record(self, row):\n            pass\n\n"
           "        def study(self, c1, c2, snd1, snd2):\n            pass\n\n        def feedback(self, text):\n            pass\n\n"
           "    screen = RobotScreen()\n    show = screen.show\n    record = screen.record\n    study = screen.study\n    feedback = screen.feedback\n\n")
    s = rep(s, old, new)
    return rep(s, "    def feedback(text):\n        pass\n\n    load_full_package()", "    load_full_package()")


ORDER = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13", "S14", "S15", "S16", "S17", "S18",
         "S19", "S20", "S21", "S22", "S23", "S24", "S25", "S27"]
