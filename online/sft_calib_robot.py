"""Answers of the lab's simulated participant for every trial of the online SFT calibration plan.

    python online/sft_calib_robot.py [--seed 1] [--out answers.json]

The same observer as the robot mode of SFT_WM_nochange_EN.py (:199 one_trial): fillers and matches are answered with a
10 % error at a fixed time; a "different" trial is one draw from the log-normal race model, whose accuracy and speed
rise with the difference. online/sft_calib_browser_test.js presses these keys at these times, so that the page, the
converter and the offline fit can be checked end to end against a listener whose curve is known.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from adaptive_vawm_EN import load_full_package, to_model_units  # noqa: E402

if __name__ == "__main__":
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "sft_calib", "robot_answers.json")
    load_full_package()
    from adaptivesft.race import lnrm_random
    rng = np.random.default_rng(seed)
    ans = {}
    for t in json.load(open(os.path.join(HERE, "sft_calib", "conditions.json"), encoding="utf-8"))["trials"]:
        if t["other"] != "T":
            key, rt = ("y" if rng.uniform() < 0.10 else "n"), 0.9
        elif t["is_match"]:
            key, rt = ("n" if rng.uniform() < 0.10 else "y"), 0.8
        else:
            u = to_model_units(t["dim"], t["x"])
            r, c = lnrm_random([-1.0 + 1.0 * u - 0.12 * u * u], 1.0, 0.5, 0.2, rng)
            key, rt = ("n" if c[0] == 1 else "y"), float(r[0])
        ans[f"{t['phase']}_{t['dim']}_{t['row']}"] = dict(key=key, rt_ms=round(rt * 1000))
    json.dump(ans, open(out, "w"), indent=0)
    rts = [a["rt_ms"] for a in ans.values()]
    print(f"{len(ans)} answers (seed {seed}) -> {out}; rt {min(rts)}-{max(rts)} ms, {sum(r > 3000 for r in rts)} slower than the 3 s window")
