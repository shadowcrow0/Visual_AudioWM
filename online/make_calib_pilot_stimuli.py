"""Build the ONLINE calibration pilot (online/calib_pilot/): 216 different + 108 same consonant pairs,
spread along the acoustic axis (spectrogram difference in our noise), every syllable pre-mixed.

    python online/make_calib_pilot_stimuli.py            # version 3: 0 dB and -3 dB interleaved; writes calib_pilot/stim/*.wav, conditions.json, design.*
    python online/pack_stimuli.py calib_pilot            # stim/ -> bundles/
    python online/check_pavlovia_deploy.py --write-manifest
    python online/make_calib_pilot_stimuli.py --snr 6 --out DIR    # version 1 (+6 dB, what CAL01 heard) rebuilt into DIR, byte-identical conditions.json
    python online/make_calib_pilot_stimuli.py --snr 3 --out DIR    # version 2 (+3 dB, what CAL02 heard), likewise

Versions. v1 = +6 dB, built 2026-11-25, one session (CAL01): too easy for him, six of the eight bins at ceiling
(review/pilot_2026-11-26_CAL01_calib_pilot.md). v2 = +3 dB, built 2026-11-26, one session (CAL02): the curve's
midpoint was reached but only the lowest bin sat near it (review/pilot_2026-12-01_CAL02_calib_pilot_snr3.md). Between v1
and v2 only SNR changed: same bins, same rules, same PLAN_SEED; the plan differs because every x is smaller in more
noise, so other pair x talker units land in each bin. The noise seeds depend on the row number only.

v3 (2026-12-02, DECISIONS 30) = TWO SNRs, 0 dB and -3 dB, in one session, the trials of both shuffled together by the
browser. Per SNR: 108 different + 54 same. What changed besides the SNRs, and why:
- Interleaved, not blocked. One session cannot separate "the second block was harder" from "the listener was tired or
  had learned the task" (in the 2026-11-18 pilot false alarms fell from .35 to .21 within one block). Shuffled together,
  both SNRs get the same share of early and late trials. The cost: the listener cannot settle on one noise level; the
  "same" trials are split by SNR (54 each) so the false-alarm rate is still measured per SNR.
- Bins are finer where the curve is: 0.5-dB bins from 0 to 3 dB, 1-dB bins from 3 to 6 dB, 12 trials per bin and SNR.
  Both listeners' curves so far rise between about 0.5 and 2.5 dB and are flat above 3 dB; v1 and v2 spent five of
  eight bins on the flat part and none below 0.5 dB.
- Each voicing-only pair appears once per voice group at each SNR (one order at 0 dB, the other at -3 dB): 21 per SNR,
  42 in the session as before.
- Every trial row carries its own snr_db; the data file has it per trial. conditions.json has snr_db = null and snrs.

Why a second pilot instead of changing online/snr_pilot/: that one produced WEB01's data and must stay rebuildable.
What is different here (review/evaluation_2026-11-24_current_vs_proposed_sound_scale.md §7, step 1):
- (v1, v2) One SNR. A single 72-trial block per SNR could not be calibrated for either listener; ~216 trials at one SNR can.
- The unit is pair x talker and its x is the acoustic difference of THAT talker's two files at this SNR
  (analyze/acoustic_scale_compute.py, columns ex_T01..ex_T12), not the d' table. Trials fill 1-dB bins from 0.5 to 8.5 dB
  as evenly as the material allows, so the slope AND the ceiling are sampled.
- The seven voicing-only pairs (b-p, d-t, g-k, f-v, s-z, th-dh, sh-zh) are forced in, both orders, one per voice group:
  the d' table calls them easy, the acoustic scale calls them hard, and no listener has been tested on them in noise.
- The 12 talker labels are three near-identical voices (T01-T06, T07-T09, T10-T12; analyze/stimuli_voice_check.py),
  so sampling is balanced over the three GROUPS and the group is logged.
- Within each bin the pair types (stop/fricative/nasal, within or across class) are spread as far as the material allows,
  so that "large difference" is not just "contains sh" and "small" is not just "b v k p". design.csv shows what was achieved.
- Seeds are written as STRINGS: a browser stores 64-bit integers as doubles and rounds them.

The plan is fixed by PLAN_SEED (same for every participant); the browser shuffles the order per participant.
"""
import csv
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import sft_noise  # noqa: E402
import make_snr_pilot_stimuli as snr_pilot  # noqa: E402   (headphone-check tones: same generator)
from adaptive_vawm_EN import TALKERS, audio_x, feature_distance, load_dprime, sound_file  # noqa: E402

def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


SNRS = [float(v) for v in str(_arg("--snr", "0,-3")).split(",")]      # v3 = "0,-3" (default, deployed); v1 = "6"; v2 = "3"
MULTI = len(SNRS) > 1
SNR = SNRS[0]                                    # the one SNR of v1 / v2; in v3 every row has its own
BUILT = {(6.0,): "2026-11-25", (3.0,): "2026-11-26", (0.0, -3.0): "2026-12-02"}   # written into conditions.json; a fixed date per version keeps the file reproducible
N_DIFF, N_SAME = 216, 108
EDGES = (np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]) if MULTI      # v3: 9 bins, fine where the curve rises
         else np.arange(0.5, 9.0, 1.0))          # v1, v2: 8 bins: 0.5-1.5, ..., 7.5-8.5 dB
PLAN_SEED = 20261125
OUT = os.path.abspath(_arg("--out", os.path.join(HERE, "calib_pilot")))
STIM = os.path.join(OUT, "stim")
PAIRS_CSV = os.path.join(ROOT, "analyze", "out", "acoustic_scale_pairs.csv")
pairs_csv_snr = lambda snr: os.path.join(ROOT, "analyze", "out", f"acoustic_scale_pairs_snr{snr:g}.csv")    # for an SNR the main table does not have

GROUPS = {"G1": TALKERS[0:6], "G2": TALKERS[6:9], "G3": TALKERS[9:12]}       # analyze/stimuli_voice_check.py
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}
CLASS = {**{c: "S" for c in "ptkbdg"}, **{c: "F" for c in ("f", "theta", "s", "sh", "v", "eth", "z", "zh")}, "m": "N", "n": "N"}
VOICING = [("p", "b"), ("t", "d"), ("k", "g"), ("f", "v"), ("theta", "eth"), ("s", "z"), ("sh", "zh")]
pair_key = lambda a, b: "-".join(sorted([a, b]))
pair_type = lambda a, b: "".join(sorted([CLASS[a], CLASS[b]], key="SFN".index))        # SS, SF, SN, FF, FN, NN


def load_acoustic(SNR=SNR):
    PAIRS_CSV_SNR = pairs_csv_snr(SNR)
    """{(pair, talker): x} and {pair: 12-talker mean} at SNR, from analyze/acoustic_scale_compute.py.

    The main table (acoustic_scale_pairs.csv) holds the SNRs listeners were tested at (12 / 6 / 0 / -6 dB). For any other
    SNR the same functions are run for that one SNR and cached next to it; the algorithm is not touched, only the module's
    SNR list (analyze/snr_candidates_compare.py does the same and checks that 0 and 6 dB come out identical to the table).
    """
    def read(path):
        x, mean = {}, {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["snr"] in ("clean",) or float(r["snr"]) != SNR:
                        continue
                    p = pair_key(r["a"], r["b"])
                    mean[p] = float(r["excess"])
                    for t in TALKERS:
                        x[(p, t)] = float(r[f"ex_{t}"])
        return x, mean

    x, mean = read(PAIRS_CSV)
    if not mean:
        x, mean = read(PAIRS_CSV_SNR)
    if not mean:
        # In a SEPARATE process: acoustic_scale_compute sets sft_noise.NOISE_LEAD_MS = 450 for its analysis window
        # (acoustic_scale_compute.py:39). Imported here, it would lengthen the noise lead of every stimulus rendered below
        # (this happened once on 2026-11-26: files came out 0.3 s longer; caught by the bundle size, never deployed).
        import subprocess
        os.makedirs(os.path.dirname(PAIRS_CSV_SNR), exist_ok=True)
        code = ("import sys; sys.path.insert(0, 'analyze'); import acoustic_scale_compute as M; "
                f"M.SNRS = [{SNR!r}]; M.pairs(M.features()).to_csv({PAIRS_CSV_SNR!r}, index=False)")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
        x, mean = read(PAIRS_CSV_SNR)
    if len(mean) != 120:
        raise SystemExit(f"expected 120 pairs at {SNR:g} dB, found {len(mean)} (looked in {PAIRS_CSV} and {PAIRS_CSV_SNR})")
    return x, mean


def bin_of(v):
    return int(np.clip(np.searchsorted(EDGES, v, side="right") - 1, 0, len(EDGES) - 2))


def make_plan(rng, X, XMEAN, table, n_diff=None, n_same=None, snr=None, vk=0):
    """v1 / v2 (snr=None): the whole plan, as rows. v3 (snr given): the trials of ONE SNR, not yet numbered; main() merges
    the SNRs and numbers the rows with rows_from(). The random calls of the snr=None path are exactly those of v1 / v2."""
    n_diff = N_DIFF if n_diff is None else n_diff
    n_same = N_SAME if n_same is None else n_same
    dp = {(c, f): d for c, lst in table.items() for f, d in lst}
    nb = len(EDGES) - 1
    use_pair, use_cons, use_talker, use_unit = {}, {}, {}, {}
    first = {}                                         # per pair: how often its alphabetically first consonant was heard first
    bins = [[] for _ in range(nb)]

    def add(p, t, forced_order=None, voicing=False):
        a, b = p.split("-")
        if forced_order is None:
            k = first.get(p, 0)
            forced_order = (a, b) if k <= 0 else (b, a)          # alternate the order within a pair
        first[p] = first.get(p, 0) + (1 if forced_order[0] == a else -1)
        for d, key in ((use_pair, p), (use_talker, t), (use_unit, (p, t)), (use_cons, a), (use_cons, b)):
            d[key] = d.get(key, 0) + 1
        bins[bin_of(X[(p, t)])].append(dict(consonant=forced_order[0], foil=forced_order[1], talker=t, voicing_only=int(voicing)))

    # 1. the voicing-only pairs: one talker per voice group, both orders -> 6 trials per pair
    vkeys = [pair_key(a, b) for a, b in VOICING]
    for p in vkeys:
        a, b = p.split("-")
        for g, ts in GROUPS.items():
            t = min(ts, key=lambda u: (use_talker.get(u, 0), rng.random()))
            if snr is None:
                add(p, t, (a, b), True); add(p, t, (b, a), True)
            else:                                      # v3: one order per voice group here, the other order at the other SNR
                add(p, t, (a, b) if (list(GROUPS).index(g) + vk) % 2 == 0 else (b, a), True)

    # 2. fill the bins to the same height (water-filling: the voicing trials already sit in some of them)
    have = np.array([len(b) for b in bins]); left = n_diff - have.sum(); target = have.copy()
    while left > 0:
        i = int(np.argmin(target)); target[i] += 1; left -= 1
    cands = [(p, t) for (p, t) in X if p not in vkeys]
    for bi in np.argsort(-(target - have)):            # the emptiest bins first: they constrain the usage counts least
        pool = [(p, t) for (p, t) in cands if bin_of(X[(p, t)]) == bi and EDGES[0] <= X[(p, t)] < EDGES[-1]]
        while len(bins[bi]) < target[bi]:
            if not pool:
                raise SystemExit(f"bin {bi} ran out of pair x talker units")
            here = bins[bi]
            n_type = lambda ty: sum(pair_type(r["consonant"], r["foil"]) == ty for r in here)
            n_group = lambda g: sum(GROUP_OF[r["talker"]] == g for r in here)
            n_pair = lambda p: sum(pair_key(r["consonant"], r["foil"]) == p for r in here)

            def cost(u):
                p, t = u; a, b = p.split("-")
                return (use_unit.get(u, 0) * 100               # the same two files again only as a last resort
                        + 6 * n_pair(p) + 4 * n_type(pair_type(a, b)) + 3 * n_group(GROUP_OF[t])
                        + 2 * use_pair.get(p, 0) + max(use_cons.get(a, 0), use_cons.get(b, 0)) / 4 + use_talker.get(t, 0) / 6
                        + rng.random() * 0.5)
            u = min(pool, key=cost)
            if use_unit.get(u, 0) >= 2:
                pool.remove(u); continue                         # both orders of this unit are used
            add(*u)
    diff = [r for b in bins for r in b]

    # 3. same trials: every consonant twice in every voice group (96) + 12 more, 4 per group, on 12 different consonants
    cons = sorted(table)
    same = [(c, g) for c in cons for g in GROUPS for _ in range(2 if snr is None else 1)]      # v3: once per group (48) + 6 more
    extra = list(rng.permutation(cons))[:12 if snr is None else 6]
    same += [(c, list(GROUPS)[i % 3]) for i, c in enumerate(extra)]
    for c, g in same[:n_same]:
        t = min(GROUPS[g], key=lambda u: (use_talker.get(u, 0), rng.random()))
        use_talker[t] = use_talker.get(t, 0) + 1
        diff.append(dict(consonant=c, foil=c, talker=t, voicing_only=0, is_same=1))

    for r in diff:                                     # what a row needs from this SNR's tables, so that several SNRs can be merged first
        same_ = int(r.get("is_same", 0)); p = pair_key(r["consonant"], r["foil"])
        r["_x"] = None if same_ else X[(p, r["talker"])]; r["_xm"] = None if same_ else XMEAN[p]; r["_snr"] = snr
    return diff if snr is not None else rows_from(rng, diff, dp)


def rows_from(rng, diff, dp):
    """Shuffle the trials into plan order and number them; the row number fixes the noise seeds."""
    order = rng.permutation(len(diff))
    rows = []
    for i, k in enumerate(order, 1):
        r = diff[k]; c, f, t = r["consonant"], r["foil"], r["talker"]; same_ = int(r.get("is_same", 0)); p = pair_key(c, f)
        x = None if same_ else round(r["_x"], 4)
        rows.append(dict(row=i, is_same=same_, consonant=c, foil=f, talker=t, group=GROUP_OF[t],
                         pair=None if same_ else p, pair_type=None if same_ else pair_type(c, f), voicing_only=r["voicing_only"],
                         x_acoustic=x, x_acoustic_pair=None if same_ else round(r["_xm"], 4), bin=None if same_ else bin_of(r["_x"]),
                         mn_dprime=None if same_ else audio_x(dp[(c, f)]), feature_distance=None if same_ else feature_distance(c, f),
                         snd1=sound_file(t, c), snd2=sound_file(t, f),
                         seed1=str(sft_noise.seed_for("calib_pilot", i, 1)), seed2=str(sft_noise.seed_for("calib_pilot", i, 2))))
        if r["_snr"] is not None:
            rows[-1]["snr_db"] = r["_snr"]             # v3 only: v1 / v2 rows stay byte-identical without the key
    return rows


def design_table(rows, snr=None):
    """One line per bin: how many trials, how the pair types / voice groups / consonants are spread (v3: of one SNR)."""
    out = []
    types = ["SS", "SF", "SN", "FF", "FN", "NN"]
    for bi in range(len(EDGES) - 1):
        sub = [r for r in rows if not r["is_same"] and r["bin"] == bi and (snr is None or r["snr_db"] == snr)]
        cons = [c for r in sub for c in (r["consonant"], r["foil"])]
        top = sorted({c: cons.count(c) for c in set(cons)}.items(), key=lambda kv: (-kv[1], kv[0]))[:3]     # ties by name: set order differs between runs
        out.append(dict(**({} if snr is None else {"snr_db": f"{snr:g}"}), bin=f"{EDGES[bi]:.1f}-{EDGES[bi + 1]:.1f}", n=len(sub), voicing_only=sum(r["voicing_only"] for r in sub),
                        distinct_pairs=len({r["pair"] for r in sub}), **{ty: sum(r["pair_type"] == ty for r in sub) for ty in types},
                        **{g: sum(r["group"] == g for r in sub) for g in GROUPS},
                        most_frequent=" ".join(f"{c}:{n}" for c, n in top), share_with_sh=round(np.mean([("sh" in (r["consonant"], r["foil"])) for r in sub]), 2) if sub else 0))
    return out


def design_figure_multi(rows, path):
    """v3: one panel per SNR. Figure text in English (2026-12-02)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "figure.dpi": 200, "axes.unicode_minus": False})
    types = [("SS", "stop-stop", "#1f618d"), ("SF", "stop-fricative", "#5dade2"), ("SN", "stop-nasal", "#a9cce3"),
             ("FF", "fricative-fricative", "#b9770e"), ("FN", "fricative-nasal", "#f0b27a"), ("NN", "nasal-nasal", "#7d3c98")]
    fig, axes = plt.subplots(len(SNRS), 1, figsize=(8.4, 3.3 * len(SNRS)), sharex=True, sharey=True)
    for ax, snr in zip(np.atleast_1d(axes), SNRS):
        tab = design_table(rows, snr); xs = np.arange(len(tab)); bottom = np.zeros(len(tab))
        for ty, lab, col in types:
            v = np.array([r[ty] for r in tab]); ax.bar(xs, v, 0.7, bottom=bottom, color=col, label=lab); bottom += v
        for x_, r in zip(xs, tab):
            ax.text(x_, r["n"] + 0.3, f"{r['n']}" + (f" ({r['voicing_only']} voicing)" if r["voicing_only"] else ""), ha="center", va="bottom", fontsize=7.5)
        ax.set_ylabel('"different" trials'); ax.set_ylim(0, max(bottom) + 4)
        ax.set_title(f"SNR {snr:+g} dB: {sum(r['n'] for r in tab)} different trials".replace("+0 dB", "0 dB"), loc="left", fontsize=10)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.set_xticks(xs); ax.set_xticklabels([r["bin"] for r in tab], fontsize=8)
    ax.set_xlabel("Spectrogram difference x of the two syllables at that SNR (dB)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def design_figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "figure.dpi": 200, "axes.unicode_minus": False})
    types = [("SS", "塞音-塞音", "#1f618d"), ("SF", "塞音-擦音", "#5dade2"), ("SN", "塞音-鼻音", "#a9cce3"),
             ("FF", "擦音-擦音", "#b9770e"), ("FN", "擦音-鼻音", "#f0b27a"), ("NN", "鼻音-鼻音", "#7d3c98")]
    tab = design_table(rows); xs = np.arange(len(tab)); bottom = np.zeros(len(tab))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for ty, lab, col in types:
        v = np.array([r[ty] for r in tab]); ax.bar(xs, v, 0.7, bottom=bottom, color=col, label=lab); bottom += v
    for x_, r in zip(xs, tab):
        ax.text(x_, r["n"] + 0.4, f"{r['n']}" + (f"（清濁 {r['voicing_only']}）" if r["voicing_only"] else ""), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([r["bin"] for r in tab]); ax.set_xlabel(f"頻譜圖上的差別 x (dB，該說話者，{SNR:+g} dB 噪音)")
    ax.set_ylabel("「不同」題數"); ax.set_ylim(0, max(bottom) + 5); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title(f"校準前測的 {N_DIFF} 題「不同」：每 1 dB 一格的題數與子音類別組成", loc="left", fontsize=10.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    os.makedirs(STIM, exist_ok=True)
    tables = {snr: load_acoustic(snr) for snr in SNRS}
    X, XMEAN = tables[SNR]
    if (sft_noise.NOISE_LEAD_MS, sft_noise.NOISE_TAIL_MS) != (150.0, 100.0):
        raise SystemExit(f"sft_noise lead / tail is {sft_noise.NOISE_LEAD_MS} / {sft_noise.NOISE_TAIL_MS} ms, not the experiment's 150 / 100: "
                         "something imported in this process changed it; the stimuli would not be the experiment's")
    rng = np.random.default_rng(PLAN_SEED)
    table = load_dprime()
    if MULTI:
        units = []
        for k, snr in enumerate(SNRS):
            units += make_plan(rng, *tables[snr], table, n_diff=N_DIFF // len(SNRS), n_same=N_SAME // len(SNRS), snr=snr, vk=k)
        rows = rows_from(rng, units, {(c, f): d for c, lst in table.items() for f, d in lst})
    else:
        rows = make_plan(rng, X, XMEAN, table)
    for r in rows:
        for slot in (1, 2):
            fn = f"r{r['row']:03d}_s{slot}.wav"
            sft_noise.rebuild(r[f"snd{slot}"], r.get("snr_db", SNR), int(r[f"seed{slot}"]), os.path.join(STIM, fn))
            r[f"file{slot}"] = "stim/" + fn
    snr_pilot.STIM = STIM                                           # write the headphone tones next to our syllables
    hp = snr_pilot.headphone_check(np.random.default_rng(PLAN_SEED + 1))
    tab = [line for snr in SNRS for line in design_table(rows, snr)] if MULTI else design_table(rows)
    cond = dict(design="calib_pilot", snr_db=None if MULTI else SNR, n_different=N_DIFF, n_same=N_SAME, bin_edges=[float(e) for e in EDGES], plan_seed=PLAN_SEED,
                groups=GROUPS, trials=rows, headphone_check=hp, built=BUILT.get(tuple(SNRS), "unversioned"))
    if MULTI:
        cond.update(snrs=SNRS, version=3)              # added keys only in v3: the v1 / v2 file stays byte-identical
    with open(os.path.join(OUT, "conditions.json"), "w", encoding="utf-8") as f:
        json.dump(cond, f, indent=1)
    with open(os.path.join(OUT, "design.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0])); w.writeheader(); w.writerows(tab)
    (design_figure_multi if MULTI else design_figure)(rows, os.path.join(OUT, "design.png"))
    d = [r for r in rows if not r["is_same"]]
    xs = np.array([r["x_acoustic"] for r in d])
    print(f"{len(d)} different + {len(rows) - len(d)} same at {' and '.join(f'{v:+g}' for v in SNRS)} dB; x range {xs.min():.2f}-{xs.max():.2f} dB; "
          f"{len({r['pair'] for r in d})} distinct pairs; groups {dict((g, sum(r['group'] == g for r in d)) for g in GROUPS)}")
    for r in tab:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))
    for a, b in VOICING:
        s = [r for r in d if r["pair"] == pair_key(a, b)]
        print(f"  voicing {a}-{b}: {len(s)} trials, x {min(r['x_acoustic'] for r in s):.2f}-{max(r['x_acoustic'] for r in s):.2f} dB, M&N d' {s[0]['mn_dprime']:.2f}")
    mb = sum(os.path.getsize(os.path.join(STIM, x)) for x in os.listdir(STIM)) / 1e6
    print(f"{2 * len(rows)} syllable files + {len(hp) * 3} headphone tones, {mb:.1f} MB in {STIM}")


if __name__ == "__main__":
    main()
