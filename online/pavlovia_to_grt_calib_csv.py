"""Convert a Pavlovia / jsPsych data file of the online GRT calibration (online/grt_calib/) into data/.

    python online/pavlovia_to_grt_calib_csv.py <file from Pavlovia>.csv --id GC01 [--force] [--no-replay]

--id is the participant code. The public link carries none (the page stores the session under P<date>_<time>), so the
code is given here; without --id only a file whose id came from the link itself is accepted.

Writes
  data/<id>_grt_calib_online.csv            one row per calibration trial. First the lab program's own column names, in
                                            the order GRTv3_ada_EN.py writes them (LAB_COLS; :1594-1607, :1760-1769,
                                            :1975-1987, :2364-2375, :2395-2397, :2410-2419), then the columns only
                                            the online page has (ONLINE_COLS).
  data/<id>_grt_calib_online.json           the session in one place: final Psi estimates and levels (with their
                                            colours), accuracy, headphone check, display and audio facts, test flags,
                                            and the result of the replay.
  data/<id>_grt_calib_online_posterior.npy  the two posteriors, as the lab's agrt.savePosterior writes them (:2409).
  --plot FILE.png                           optional: the session as a figure (levels, answers, Psi's running estimate).

The replay. The recorded stimuli and answers are fed, trial by trial, to the lab's own AGRT.py. That (1) checks that
the browser's Psi proposed, on every trial, what AGRT.py proposes, and that its estimates are AGRT.py's; (2) yields the
posterior file. It needs numpy and scipy; --no-replay skips it (and the .npy).

Differences from a lab file that cannot be converted away (README.md of online/grt_calib/ has the full list):
  - the lab's clock columns (`*.started`, `mask_onset`, ...) and Builder's bookkeeping columns do not exist online;
    onsets relative to the trial start are in `onsets_ms`;
  - `studyUR`..., `cue_audi` and the `snd_*` summaries name the pre-mixed file instead of a per-session wav path;
  - a value the lab leaves as Python's None is an empty cell.
"""
import argparse
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from pavlovia_to_perception_csv import val, write_if_same_or_new  # noqa: E402   (same rules for null cells and for never overwriting a session)
import mouse_measures  # noqa: E402   (the trajectory measures: the lab program computes them with the same function)

# The two online GRT projects (DECISIONS 46): the page writes its `design` into every row, and that picks the plan, the lab
# program the session is replayed with, the lab expName and the output name. A grt_nocue file has one more column, `procedure`.
DESIGNS = {"grt_calib": dict(exp_name="GRTv3_ada", lab="GRTv3_ada_EN.py", suffix="_grt_calib_online", extra_cols=[]),
           "grt_nocue": dict(exp_name="GRTv3_nocue", lab="GRTv3_nocue_EN.py", suffix="_grt_nocue_online", extra_cols=["procedure"]),
           # The retro-cue project (DECISIONS 55): the columns of GRTv3_retrocue_EN.py's design (kind of trial, the items' shapes and
           # kinds of noise, the cue, the probe's form), the main block's number, and the two SNR levels the page played after the
           # calibration (the pre-mixed levels nearest to final_snr_hi / final_snr_lo).
           "grt_retrocue": dict(exp_name="GRTv3_retrocue", lab="GRTv3_retrocue_EN.py", suffix="_grt_retrocue_online",
                                extra_cols=["procedure", "block", "cue_type", "item_shape", "item_kind", "cue_shape", "cue_kind", "cue_noise", "cue_file", "cue_seed",
                                            "cue_dur", "cue_gap", "cue_dur_measured", "probe_form", "probe_shape", "probe_kind", "main_snr_hi", "main_snr_lo"])}
BUILD = {"grt_nocue": "make_grt_nocue_stimuli", "grt_retrocue": "make_grt_retrocue_stimuli"}   # the generator whose configured() reads that project's lab program
PLAN = os.path.join(HERE, "grt_calib", "conditions.json")        # grt_calib's plan; convert() reads the plan of the file's own design
SLOTS = ["UR", "UL", "BL", "BR"]                                  # the lab's NAMES, the order of POS
MT_COLS = [k if k.startswith("mt_") else "mt_" + k for k in mouse_measures.columns({s_: None for s_ in SLOTS})]
LAB_COLS = ["participant", "expName", "phase", "is_practice", "trial_i", "colour_arc_lo", "colour_arc_hi", "snr_hi", "snr_lo",
            "quad_content", "time_perm", "target_serial", "studyUR", "studyUL", "studyBL", "studyBR",
            "mask_dur", "mask_visual", "mask_audio", "mask_vis_seed", "mask_noise_seed", "mask_noise_db", "mask_noise_rms", "mask_ref_rms", "snd_mask",
            "cue_valid", "relation", "relation_name", "target_item", "cued_item", "target_quad", "cue_idx", "cue_color", "cue_audi",
            "target_snr", "cued_snr", "POS_cue", "target_pos",
            "opt_perm", "pressed_key", "chosen_slot", "chosen_item", "chosen_color", "chosen_label", "target_label", "outcome", "err_rel", "err_rel_name", "is_correct", "rt",
            # the mouse answer, as the lab program writes it (GRTv3_ada_EN.py, RESPONSE_MODE 'mouse'): the trajectory in deg and s,
            # then mouse_measures.columns() with the prefix mt_
            "response_mode", "mt_x", "mt_y", "mt_t", "mt_clicks_outside", "init_limit_s", "init_late"] + MT_COLS + [
            "snd_item0", "snd_item1", "snd_item2", "snd_item3", "snd_probe", "adapt_x", "adapt_resp", "adapt_corr",
            "psi_col_alpha", "psi_col_beta", "psi_snd_alpha", "psi_snd_beta",
            "final_colour_arc_lo", "final_colour_arc_hi", "final_snr_hi", "final_snr_lo", "snr_token", "snr_lim"]
ONLINE_COLS = ["block_trial", "adapt_index", "colour_hex_lo", "colour_hex_hi",
               "item0_file", "item0_db", "item0_seed", "item1_file", "item1_db", "item1_seed", "item2_file", "item2_db", "item2_seed",
               "item3_file", "item3_db", "item3_seed", "probe_file", "probe_db", "probe_seed", "mask_file",
               "psi_alpha", "psi_beta", "psi_next_index", "psi_next_x",
               "px_per_deg", "viewport_w", "viewport_h", "fullscreen", "device_pixel_ratio",
               "audio_sample_rate", "audio_base_latency", "audio_output_latency",
               "onsets_ms", "late_max_ms", "frame_gap_max_ms", "hidden_during_trial", "time_elapsed", "order_seed", "source",
               "resp_limit_s", "native_english", "wired_headphones",      # version 2: the answer limit and the two yes/no questions
               # version 3, the mouse: what only the page knows
               "mt_init_ms", "mt_end", "mt_confirm_time", "drag_ok", "mt_release_ms", "mt_release_slot", "mt_releases", "hold_ok", "hold_broken", "hold_press_ms", "hold_wait_ms", "hold_ignored", "pointer_type", "uses_mouse", "pointer_fine",
               "mouse_check_ms", "mouse_check_refused",
               # version 4: full screen and zoom (void = what was lost during the trial), and the per-trial uploads before this trial
               "void", "fs_exits", "zoom_events", "zoom_seen", "fs_gate_ms", "dpr_start", "screen_w", "screen_h",
               "save_ok", "save_fail", "save_last_ms", "save_last_rows",
               "psi_engine",                                                # version 5: "wasm:" + the first 12 digits of the module's checksum
               "night_light_off"]                                           # version 6: the answer to "night-light filter switched off?" (1 = yes)
EXP_NAME = "GRTv3_ada"            # expName of the lab program (GRTv3_ada_EN.py:55); `source` says the row is from the online page
SUFFIX = "_grt_calib_online"


def pylist(s):
    """'[0,3,2,1]' as the lab writes a list: '[0, 3, 2, 1]'."""
    return str(json.loads(s))


def pybool(v):
    return {"true": "True", "false": "False"}.get(str(v).lower(), v)


def plan_index(plan):
    """file name -> its plan entry (dB, seed, ...), for every pre-mixed sound."""
    S = plan["sound"]
    out = {s["file"]: s for lv in S["levels"] for key in ("hi", "lo") for s in lv[key]}
    out.update({s["file"]: s for s in S["fixed"]["samples"]})
    out.update({s["file"]: s for s in S["mask"]["samples"]})
    if "pulsing" in S:                                     # grt_retrocue: every level again in pulsing noise, and the cue noises (no speech)
        out.update({s["file"]: s for lv in S["pulsing"]["levels"] for key in ("hi", "lo") for s in lv[key]})
        out.update({s["file"]: s for s in S["pulsing"]["fixed"]})
        out.update({s["file"]: s for k in S["kinds"] for s in S["cue"]["samples"][k]})
    return out


def replay(rows, finals, design="grt_calib"):
    """Run the recorded session through the lab's AGRT.py. Returns (summary dict, the two posteriors)."""
    import numpy as np
    import make_grt_calib_stimuli as G
    if design in BUILD:                                    # the AGRTHandler call is rebuilt from that project's own lab program
        import importlib
        with importlib.import_module(BUILD[design]).configured():
            ns = G.lab_namespace(psi=True)
    else:
        ns = G.lab_namespace(psi=True)
    agrt = ns["agrt"]
    out = dict(n_trials=0, proposals_same=0, ties_resolved=0, proposals_different=[], max_abs_alpha_diff=0.0, max_rel_beta_diff=0.0)
    for phase, psi in (("adapt_col", agrt._psi1), ("adapt_snd", agrt._psi2)):
        for r in [r for r in rows if r["phase"] == phase]:
            k = int(r["adapt_index"]); own = int(psi.nextIntensityIndex)
            out["n_trials"] += 1
            if own == k:
                out["proposals_same"] += 1
            else:
                E = psi._expectedEntropyX.ravel()
                if E[k] - E.min() <= 1e-12:          # numpy and the page each took one member of a tie (psi.js, TIE_TOL)
                    out["ties_resolved"] += 1
                else:
                    out["proposals_different"].append(dict(phase=phase, trial_i=int(r["trial_i"]), page=k, agrt=own))
                psi.nextIntensityIndex, psi.nextIntensity = k, psi.x[k]      # what was actually shown is what is replayed
            if float(psi.x[k]) != float(r["adapt_x"]):
                raise SystemExit(f"trial_i {r['trial_i']}: adapt_x {r['adapt_x']} is not grid point {k} ({float(psi.x[k])!r}) of the lab's Psi: not this plan's data?")
            if val(r["adapt_resp"]) is not None:
                psi.update(int(float(r["adapt_resp"])))
            a, b = (float(v) for v in psi.estimateLambda())
            out["max_abs_alpha_diff"] = max(out["max_abs_alpha_diff"], abs(a - float(r["psi_alpha"])))
            out["max_rel_beta_diff"] = max(out["max_rel_beta_diff"], abs(b - float(r["psi_beta"])) / b)
    lams = agrt.estimateLambda()
    (c_lo, c_hi), (s_lo, s_hi) = agrt.estimateGRTintensities(ns["OVERALL_ACC"], lams)          # GRTv3_ada_EN.py:2550-2558
    arc = ns["_LUT_ARC"]
    c_lo, c_hi = (float(np.clip(v, arc[0], arc[-1])) for v in (c_lo, c_hi))
    s_lo, s_hi = (float(np.clip(v, -ns["SNR_LIM"], ns["SNR_LIM"])) for v in (s_lo, s_hi))
    out["agrt_py"] = dict(psi_col_alpha=float(lams[0][0]), psi_col_beta=float(lams[0][1]), psi_snd_alpha=float(lams[1][0]), psi_snd_beta=float(lams[1][1]),
                          final_colour_arc_lo=c_lo, final_colour_arc_hi=c_hi, final_snr_hi=s_hi, final_snr_lo=s_lo,
                          final_colour_hex_lo=ns["colour_for"](c_lo), final_colour_hex_hi=ns["colour_for"](c_hi))
    if finals:
        out["max_abs_final_diff"] = max(abs(out["agrt_py"][k] - float(finals[k])) for k in finals)
    out["agrees_with_agrt_py"] = (not out["proposals_different"] and out["max_abs_alpha_diff"] < 1e-9 and out["max_rel_beta_diff"] < 1e-9
                                  and out.get("max_abs_final_diff", 0.0) < 1e-9)
    post = np.array((agrt._psi1.savePosterior(), agrt._psi2.savePosterior()))                  # AGRT.py:422
    return out, post


def plot(out, summ, path, truth=None):
    """One panel per block: the level Psi proposed on every trial (filled = answered "pink" / "[bi]"), Psi's running
    estimate of alpha with +/- beta, and the two levels the main task would get. Figure text in English."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 150, "axes.unicode_minus": False})
    blocks = [("adapt_col", "Colour block", "colour arc x (dE00)", 'answered "pink"', ("final_colour_arc_lo", "final_colour_arc_hi")),
              ("adapt_snd", "Sound block", "SNR x (dB)", 'answered "[bi]"', ("final_snr_lo", "final_snr_hi"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax, (ph, title, ylab, lab1, fin), tr in zip(axes, blocks, (truth or [None, None, None, None])[0::2]):
        b = [r for r in out if r["phase"] == ph]
        if not b:
            ax.set_visible(False); continue
        n = [int(r["block_trial"]) for r in b]; x = [float(r["adapt_x"]) for r in b]; resp = [r["adapt_resp"] for r in b]
        a = [float(r["psi_alpha"]) for r in b]; be = [float(r["psi_beta"]) for r in b]
        ax.fill_between(n, [u - v for u, v in zip(a, be)], [u + v for u, v in zip(a, be)], color="#c9d6e8", lw=0, label="Psi alpha +/- beta")
        ax.plot(n, a, color="#1f4e79", lw=1.6, label="Psi alpha (posterior mean)")
        for want, face, lab in (("1", "#444444", lab1), ("0", "white", "answered the other")):
            k = [i for i, r_ in enumerate(resp) if str(r_) == want]
            ax.scatter([n[i] for i in k], [x[i] for i in k], s=16, facecolor=face, edgecolor="#444444", lw=0.8, zorder=3, label=lab)
        if tr is not None:
            ax.axhline(tr, color="#b03a2e", lw=1.2, ls="--", label="simulated observer's alpha")
        if summ["final"].get(fin[0]) is not None:
            for v in (summ["final"][fin[0]], summ["final"][fin[1]]):
                ax.axhline(v, color="#2e7d32", lw=1.0, ls=":")
            ax.plot([], [], color="#2e7d32", lw=1.0, ls=":", label="levels for the main task")
        ax.set_title(f"{title}: {len(b)} trials, alpha {a[-1]:+.2f}, beta {be[-1]:.2f}", loc="left", fontsize=10)
        ax.set_xlabel("trial in block"); ax.set_ylabel(ylab)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))      # under the axes: inside, it covers the low levels
    fig.suptitle(f"{summ['participant']}: online GRT calibration" + ("  (TEST RUN)" if summ["test_run"] else ""), x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def convert(path, new_id=None, force=False, do_replay=True, outdir=None, plot_path=None, truth=None):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    wm = sorted([r for r in rows if r.get("task") == "wm"], key=lambda r: int(r["trial_i"]))
    if not wm:
        raise SystemExit(f"{path}: no calibration trials (task = wm) in this file")
    first = wm[0]
    design = val(first.get("design"))
    if design not in DESIGNS:
        raise SystemExit(f"{path}: design is {first.get('design')!r}, not one of {sorted(DESIGNS)}")
    D = DESIGNS[design]
    plan_path = os.path.join(HERE, design, "conditions.json")
    plan = json.load(open(plan_path, encoding="utf-8"))
    if (val(first.get("version")), val(first.get("built"))) != (str(plan["version"]), plan["built"]):
        raise SystemExit(f"{path}: recorded with plan version {first.get('version')} built {first.get('built')}; online/{design}/conditions.json is "
                         f"version {plan['version']} built {plan['built']}. Convert with the plan the session ran on.")
    if new_id is None and val(first.get("id_source")) != "link":
        raise SystemExit(f"{path}: the id {first['participant']!r} was made up by the page; give the participant code with --id")
    pid = new_id or first["participant"]
    files = plan_index(plan); C = plan["constants"]; P = plan["geometry"]["pos"]
    stored = any(r.get("trial_type") == "pavlovia" for r in rows)
    source = "pavlovia" if stored else "local download"

    def summary(file):
        s = files[file]
        return (f"{plan['sound']['token']}|{s['db']:+.2f}dB|seed={s['seed']}|{file}"           # the form of snr_runtime.py (SNRStimulus.make, 'summary')
                + ("" if s.get("kind", "steady") == "steady" else f"|{s['kind']}"))

    out, bad, bad_init = [], [], []
    targets = dict(zip(SLOTS, [tuple(c) for c in P]))             # option centres in degrees
    if plan["geometry"]["names"] != SLOTS:
        raise SystemExit("the plan's option order is not UR, UL, BL, BR")
    for r in wm:
        for tag in ("item0", "item1", "item2", "item3", "probe"):                             # what the page logged must be what the plan says the file is
            s = files.get(r[f"{tag}_file"])
            if s is None or str(s["seed"]) != r[f"{tag}_seed"] or float(s["db"]) != float(r[f"{tag}_db"]):
                bad.append(f"trial_i {r['trial_i']} {tag}: {r[f'{tag}_file']} seed {r[f'{tag}_seed']} dB {r[f'{tag}_db']}")
        m = files.get(r["mask_file"])
        if m is None or str(m["seed"]) != r["mask_noise_seed"]:
            bad.append(f"trial_i {r['trial_i']} mask: {r['mask_file']} seed {r['mask_noise_seed']}")
        if val(r.get("cue_file")) is not None:                                                # grt_retrocue: the cue's noise
            c = files.get(r["cue_file"])
            if c is None or str(c["seed"]) != r["cue_seed"] or c["kind"] != r["cue_kind"]:
                bad.append(f"trial_i {r['trial_i']} cue: {r['cue_file']} seed {r['cue_seed']} kind {r['cue_kind']}")
        pos = lambda q: str((P[q][0], P[q][1]))
        row = {k: val(r.get(k)) for k in LAB_COLS + ONLINE_COLS + D["extra_cols"]}
        row.update(participant=pid, expName=D["exp_name"], source=source,
                   is_practice=pybool(r["is_practice"]), mask_visual=pybool(r["mask_visual"]), mask_audio=pybool(r["mask_audio"]), is_correct=pybool(r["is_correct"]),
                   quad_content=pylist(r["quad_content"]), time_perm=pylist(r["time_perm"]), opt_perm=pylist(r["opt_perm"]),
                   rt=None if val(r["rt"]) is None else float(r["rt"]) / 1000.0,              # the lab writes seconds
                   cue_audi=r["probe_file"], POS_cue=None if val(r["cue_idx"]) is None else pos(int(r["cue_idx"])), target_pos=pos(int(r["target_quad"])),
                   snd_probe=summary(r["probe_file"]),
                   snd_mask=None if m is None else f"ssn|{m['db']:+.2f}dB|seed={m['seed']}|{r['mask_file']}|scale={m['scale']:.3f}")   # GRTv3_ada_EN.py:958
        for i in range(4):
            row[f"snd_item{i}"] = summary(r[f"item{i}_file"]) if r[f"item{i}_file"] in files else None
        if design == "grt_retrocue":
            c = files.get(r["cue_file"]) if val(r.get("cue_file")) is not None else None
            row.update(item_shape=pylist(r["item_shape"]), item_kind=pylist(r["item_kind"]),
                       cue_noise=None if c is None else f"noise_alone|{c['kind']}|{c['dur']:g}s|seed={c['seed']}|{r['cue_file']}",   # the form of SNRStimulus.make_cue
                       cue_dur_measured=None if val(r.get("cue_dur_measured_ms")) is None else float(r["cue_dur_measured_ms"]) / 1000.0)   # the lab writes seconds
        # ---- the mouse trajectory: pixels and ms on the page -> degrees and seconds, then the lab's measures ----
        ppd = float(r["px_per_deg"])
        mx, my, mt = (json.loads(r[k]) for k in ("mt_x", "mt_y", "mt_t"))
        xd, yd, ts = [v / ppd for v in mx], [v / ppd for v in my], [v / 1000.0 for v in mt]
        # Where the MOVEMENT ends. Online the answer is dragged: the button is let go on the option and the option is
        # then clicked to confirm. The stretch between the two is standing on the option, not part of the way there, so
        # the measures are taken up to the release when it was on an option (mt_end = "release") and mt_confirm_time is
        # the rest. Otherwise (no release on an option, or no answer) they run to the last sample, as in the lab, where
        # the click itself ends the movement (mt_end = "click" / "limit").
        rel, rel_slot = val(r.get("mt_release_ms")), val(r.get("mt_release_slot"))
        mm, end, confirm = mouse_measures.measures_to_release(xd, yd, ts, targets, val(r["chosen_slot"]),
                                                              None if rel is None else float(rel) / 1000.0, rel_slot)
        row.update(mt_end=end, mt_confirm_time=confirm)
        row.update(mt_x=json.dumps([round(v, 3) for v in xd]), mt_y=json.dumps([round(v, 3) for v in yd]), mt_t=json.dumps([round(v, 4) for v in ts]))
        row.update({(k if k.startswith("mt_") else "mt_" + k): v for k, v in mm.items()})
        page_init = val(r["mt_init_ms"])                           # the page's own figure, used for its reminder: must be the same event
        if (page_init is None) != (mm["init_time"] is None) or (page_init is not None and abs(float(page_init) / 1000.0 - mm["init_time"]) > 0.002):
            bad_init.append(f"trial_i {r['trial_i']}: page {page_init} ms, measures {mm['init_time']}")
        out.append(row)
    if bad:
        raise SystemExit(f"{path}: {len(bad)} sound(s) in the data are not the plan's (first: {bad[0]}). The page ran on other bundles than this repository's.")

    if bad_init:
        raise SystemExit(f"{path}: the start of the movement differs between the page and mouse_measures on {len(bad_init)} trials (first: {bad_init[0]})")

    last = wm[-1]
    last_cal = ([r for r in wm if r["phase"] == "adapt_snd"] or [last])[-1]                   # the estimates are written with the last calibration trial
    finals = {k: last_cal[k] for k in ("psi_col_alpha", "psi_col_beta", "psi_snd_alpha", "psi_snd_beta", "final_colour_arc_lo", "final_colour_arc_hi", "final_snr_hi", "final_snr_lo")
              if val(last_cal.get(k)) is not None}
    rep, post = None, None
    if do_replay:
        try:
            rep, post = replay(wm, finals, design)
        except ImportError as e:
            print(f"replay skipped: {e} (numpy and scipy are needed to run AGRT.py); no posterior file is written")

    hp = [r for r in rows if r.get("task") == "hpcheck"]
    block = lambda ph: [r for r in out if r["phase"] == ph]
    med = lambda v: sorted(v)[len(v) // 2] if v else None

    def block_summary(ph):
        b = block(ph)
        if not b:
            return None
        ans = [r for r in b if r["adapt_resp"] is not None]
        num = lambda k: [r[k] for r in ans if r[k] is not None]                               # noqa: E731
        mouse = dict(median_init_time=med(num("mt_init_time")), median_hesitation=med(num("mt_hesitation")), median_pause_time=med(num("mt_pause_time")),
                     median_MAD=med(num("mt_MAD")), changed_mind=sum(r["mt_changed_mind"] == 1 for r in ans), init_late=sum(int(float(r["init_late"])) for r in b),
                     median_samples_per_s=med(num("mt_hz")),
                     hold_broken_trials=sum(int(float(r["hold_ok"])) == 0 for r in b),
                     let_go_before_an_option=sum(int(float(r["drag_ok"])) == 0 and int(float(r["hold_ok"])) == 1 for r in ans),
                     released_on_another_option=sum(r["mt_release_slot"] not in (None, r["chosen_slot"]) for r in ans),
                     median_release_to_click_s=med(num("mt_confirm_time")),
                     cue_item_delayed_trials=sum(float(r["hold_wait_ms"]) > 50 for r in b),
                     median_hold_press_ms=med([float(r["hold_press_ms"]) for r in b if r["hold_press_ms"] is not None]),
                     clicks_outside=sum(int(float(r["mt_clicks_outside"])) for r in b))
        n_void = sum(r["outcome"] == "void" for r in b)                                       # full screen or zoom lost: not given to Psi
        fl = lambda v: None if v is None else float(v)                                        # noqa: E731   (practice rows carry no Psi estimate)
        return dict(mouse=mouse, n_trials=len(b), n_answered=len(ans), n_no_response=len(b) - len(ans) - n_void, n_void=n_void,
                    correct=sum(r["is_correct"] == "True" for r in b), median_rt=med([r["rt"] for r in ans]),
                    distinct_levels=len({abs(float(r["adapt_x"])) for r in b}), psi_alpha=fl(b[-1]["psi_alpha"]), psi_beta=fl(b[-1]["psi_beta"]))

    def memory_summary():
        """grt_retrocue: the practice and the main blocks. Per kind of trial: how many, and how they were scored;
        accuracy over the trials that were not void; benefit = acc(valid) - acc(none), cost = acc(none) - acc(invalid)."""
        res = {}
        for ph in ("practice", "main"):
            b = block(ph)
            if not b:
                res[ph] = None
                continue
            by = {}
            for ty in ("valid", "invalid", "none"):
                t = [r for r in b if r["cue_type"] == ty]
                cnt = {o: sum(r["outcome"] == o for r in t) for o in ("correct", "intrusion", "other", "noresp", "void")}
                n_ok = len(t) - cnt["void"]
                by[ty] = dict(n_trials=len(t), **cnt, accuracy=None if n_ok == 0 else cnt["correct"] / n_ok)
            acc = {ty: by[ty]["accuracy"] for ty in by}
            res[ph] = dict(n_trials=len(b), by_cue_type=by, median_rt=med([r["rt"] for r in b if r["rt"] is not None]),
                           hold_broken_trials=sum(int(float(r["hold_ok"])) == 0 for r in b),
                           benefit=None if None in (acc["valid"], acc["none"]) else acc["valid"] - acc["none"],
                           cost=None if None in (acc["none"], acc["invalid"]) else acc["none"] - acc["invalid"])
        return res

    is_test = any(val(first.get(k)) is not None for k in ("test_maxtrials", "test_speed"))
    complete = len(block("adapt_col")) == C["N_ADAPT_COL"] and len(block("adapt_snd")) == C["N_ADAPT_SND"]
    memory = None
    if design == "grt_retrocue":
        memory = memory_summary()
        complete = complete and len(block("practice")) == plan["practice_wm"]["n"] and len(block("main")) == plan["main"]["blocks"] * plan["main"]["block_size"]
        # the levels played after the calibration must be the grid levels nearest to the estimates
        x = plan["psi"]["sound"]["x"]
        for r in block("practice") + block("main"):
            want = [min(x, key=lambda v: abs(v - float(finals[k]))) for k in ("final_snr_hi", "final_snr_lo")]
            if [float(r["snr_hi"]), float(r["snr_lo"])] != want:
                raise SystemExit(f"{path}: trial_i {r['trial_i']} played SNR {r['snr_hi']} / {r['snr_lo']}; the grid levels nearest to the estimates are {want}")
    fnum = lambda k: None if k not in finals else float(finals[k])
    summ = dict(participant=pid, design=design, version=plan["version"], built=plan["built"], source=source, source_file=os.path.basename(path),
                id_in_file=first["participant"], id_source=val(first.get("id_source")), order_seed=val(first.get("order_seed")),
                complete=complete, test_run=is_test, test_maxtrials=val(first.get("test_maxtrials")), test_speed=val(first.get("test_speed")),
                practice_mouse=block_summary("practice_mouse"), colour=block_summary("adapt_col"), sound=block_summary("adapt_snd"),
                **({} if memory is None else dict(practice=memory["practice"], main=memory["main"],
                                                  main_snr_played=dict(hi=val(last_cal.get("main_snr_hi")), lo=val(last_cal.get("main_snr_lo"))))),
                # what kind of file this is: the complete one (sent by Pavlovia's plugin at the end, or downloaded) or the per-trial
                # one (<...>_trials.csv, replaced after every trial: all that exists when a session was not finished)
                file_kind="per-trial upload" if os.path.basename(path).endswith("_trials.csv") else "complete file",
                uploads_before_last_trial=dict(ok=val(last.get("save_ok")), failed=val(last.get("save_fail"))),
                final={k: fnum(k) for k in ("psi_col_alpha", "psi_col_beta", "psi_snd_alpha", "psi_snd_beta", "final_colour_arc_lo", "final_colour_arc_hi", "final_snr_hi", "final_snr_lo")},
                final_colour_hex=None if rep is None else [rep["agrt_py"]["final_colour_hex_lo"], rep["agrt_py"]["final_colour_hex_hi"]],
                # version 7: where the participant came from (empty when the link had no Prolific parameters)
                prolific={k: val(first.get(k)) for k in ("prolific_pid", "prolific_study_id", "prolific_session_id")},
                screening=dict(native_english=val(first.get("native_english")), wired_headphones=val(first.get("wired_headphones")), night_light_off=val(first.get("night_light_off")),
                               uses_mouse=val(first.get("uses_mouse")), pointer_fine=val(first.get("pointer_fine")), mouse_check_refused=val(first.get("mouse_check_refused")),
                               resp_limit_s=val(first.get("resp_limit_s"))),
                headphone_check=dict(correct=sum(int(float(val(r["correct"]) or 0)) for r in hp), n=len(hp)),
                display=dict(px_per_deg=sorted({float(r["px_per_deg"]) for r in wm}), px_per_deg_lab=plan["geometry"]["px_per_deg_lab"],
                             viewport=sorted({f"{r['viewport_w']}x{r['viewport_h']}" for r in wm}), trials_fullscreen=sum(int(float(r["fullscreen"])) for r in wm),
                             full_screen_left=int(float(val(last.get("fs_exits")) or 0)), zoom_seen_times=int(float(val(last.get("zoom_events")) or 0)),
                             void_trials=sum(r["outcome"] == "void" for r in out), pixel_ratio=sorted({float(r["device_pixel_ratio"]) for r in wm}),
                             screen=f"{val(first.get('screen_w'))}x{val(first.get('screen_h'))}"),
                audio=dict(sample_rate=sorted({float(r["audio_sample_rate"]) for r in wm}), base_latency_s=val(first.get("audio_base_latency")), output_latency_s=val(first.get("audio_output_latency"))),
                timing=dict(trials_tab_hidden=sum(int(float(r["hidden_during_trial"])) for r in wm), trials_onset_late_over_50ms=sum(float(r["late_max_ms"]) > 50 for r in wm),
                            max_late_ms=max(float(r["late_max_ms"]) for r in wm), session_minutes=round(float(rows[-1]["time_elapsed"]) / 60000.0, 1)),
                replay=rep, user_agent=val(first.get("user_agent")))

    outdir = outdir or os.path.join(ROOT, "data")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, pid + D["suffix"])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LAB_COLS + ONLINE_COLS + D["extra_cols"], lineterminator="\r\n"); w.writeheader(); w.writerows(out)
    write_if_same_or_new(base + ".csv", buf.getvalue(), force)
    write_if_same_or_new(base + ".json", json.dumps(summ, indent=2), force)
    if post is not None:
        import numpy as np
        npy = base + "_posterior.npy"
        if os.path.exists(npy) and not force and not np.array_equal(np.load(npy), post):
            raise SystemExit(f"{os.path.relpath(npy, ROOT)} already exists with different content (use --id NEWID for another session, or --force)")
        np.save(npy, post)

    if plot_path:
        plot(out, summ, plot_path, truth)
    rel = os.path.relpath(base, ROOT) if base.startswith(ROOT) else base
    print(f"{pid}: {len(block('practice_mouse'))} practice + {len(block('adapt_col'))} colour + {len(block('adapt_snd'))} sound trials"
          + (f" + {len(block('practice'))} practice with the cue + {len(block('main'))} main trials" if memory else "") + f" ({source}, {summ['file_kind']})"
          + ("" if complete else "  ** NOT a complete session **") + ("  ** TEST RUN (maxtrials / speed) **" if is_test else ""))
    for name, key in (("colour", "colour"), ("sound", "sound")):
        b = summ[key]
        if b:
            print(f"  {name}: Psi alpha {b['psi_alpha']:+.2f}  beta {b['psi_beta']:.2f}   correct {b['correct']}/{b['n_trials']}   {b['distinct_levels']} distinct levels   median RT {b['median_rt']:.2f} s")
            mo = b["mouse"]; f3 = lambda v: "-" if v is None else f"{v:.2f}"                 # noqa: E731
            print(f"      mouse: start of movement {f3(mo['median_init_time'])} s, pauses {f3(mo['median_pause_time'])} s, hesitation {f3(mo['median_hesitation'])} s (medians); "
                  f"largest deviation {f3(mo['median_MAD'])} deg; first headed elsewhere {mo['changed_mind']}/{b['n_answered']}; late starts {mo['init_late']}; "
                  f"button let go before the options {mo['hold_broken_trials']}, before reaching an option {mo['let_go_before_an_option']}; "
                  f"release to confirming click {f3(mo['median_release_to_click_s'])} s; "
                  # hold_wait_ms: grt_calib = how much later than its schedule the cue item came; grt_nocue = start circle shown -> button held
                  + (f"circle held more than 50 ms after it came on {mo['cue_item_delayed_trials']}; " if design in BUILD else f"cue item delayed {mo['cue_item_delayed_trials']}; ")
                  + f"{f3(mo['median_samples_per_s'])} samples/s")
    if finals:
        print(f"  levels for the main task: colour arc {fnum('final_colour_arc_lo'):+.2f} / {fnum('final_colour_arc_hi'):+.2f} dE00"
              + (f" ({summ['final_colour_hex'][0]}, {summ['final_colour_hex'][1]})" if rep else "") + f";  SNR hi {fnum('final_snr_hi'):+.2f} / lo {fnum('final_snr_lo'):+.2f} dB")
    for ph in ("practice", "main") if memory else ():
        m = memory[ph]
        if m:
            pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"                           # noqa: E731
            print(f"  {ph}: " + ";  ".join(f"{ty} {c['correct']}/{c['n_trials']} correct" + (f" ({c['intrusion']} at the cued corner)" if ty == "invalid" else "")
                                            for ty, c in m["by_cue_type"].items())
                  + f";  benefit {pc(m['benefit'])}, cost {pc(m['cost'])};  button let go during the cue or before the frames {m['hold_broken_trials']}")
    if rep:
        print(f"  replay through AGRT.py: {rep['proposals_same']} of {rep['n_trials']} proposals identical, {rep['ties_resolved']} tie(s), {len(rep['proposals_different'])} different; "
              f"largest difference alpha {rep['max_abs_alpha_diff']:.1e}, beta {rep['max_rel_beta_diff']:.1e} (relative)"
              + ("" if rep["agrees_with_agrt_py"] else "   ** THE PAGE'S PSI DID NOT AGREE WITH AGRT.py: look at the .json **"))
    dsp = summ["display"]
    if dsp["full_screen_left"] or dsp["zoom_seen_times"] or dsp["void_trials"]:
        print(f"  full screen left {dsp['full_screen_left']}x, zoom seen {dsp['zoom_seen_times']}x: {dsp['void_trials']} trial(s) void (not given to Psi)")
    t = summ["timing"]
    if t["trials_tab_hidden"] or t["trials_onset_late_over_50ms"]:
        print(f"  timing: {t['trials_tab_hidden']} trial(s) with the tab hidden, {t['trials_onset_late_over_50ms']} with an onset more than 50 ms late (largest {t['max_late_ms']:.0f} ms)")
    print(f"  headphone check {summ['headphone_check']['correct']}/{summ['headphone_check']['n']};  {t['session_minutes']} min  -> {rel}.csv / .json" + (" / _posterior.npy" if post is not None else ""))
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pavlovia / jsPsych data file of the online GRT calibration -> data/<id>_grt_calib_online.csv, .json, _posterior.npy")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--id", default=None, help="the participant code to store the session under (the public link carries none)")
    ap.add_argument("--force", action="store_true", help="replace existing output files whose content differs")
    ap.add_argument("--no-replay", action="store_true", help="do not run the session through AGRT.py (no check, no posterior file)")
    ap.add_argument("--outdir", default=None, help="write here instead of data/ (for tests)")
    ap.add_argument("--plot", default=None, metavar="PNG", help="also draw the session (levels, answers, Psi's running estimate) into this file")
    ap.add_argument("--truth", default=None, metavar="CA,CB,SA,SB", help="with --plot, for a simulated observer: its colour alpha, beta and sound alpha, beta")
    a = ap.parse_args()
    if a.id and len(a.files) > 1:
        ap.error("--id names one participant: convert one file at a time")
    for p in a.files:
        convert(p, a.id, a.force, not a.no_replay, a.outdir, a.plot, [float(v) for v in a.truth.split(",")] if a.truth else None)
