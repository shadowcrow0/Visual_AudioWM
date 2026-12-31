"""online/sft_retrocue/ run in headless Chromium: the SFT page with a retro-cue before every probe of part 3.

Four shortened sessions (one practice set and one set of part 3; the study phase sped up; the cue interval and the
probe at their real length):

  * two with a WATCHER written here (WATCHER below: it answers every probe correctly and, from outside the page, reads
    what is on the screen): one of the project as built (probe form "as_studied"), one of a build with the other probe
    form ("neutral", made into a temporary folder by the generator). For every probe: a valid or invalid cue shows a
    grey square or circle of 100 px on the centre for the cue interval, a no-cue probe shows the fixation cross and no
    shape; the probe is drawn in the shape the plan names (square / circle, or a diamond); the two studied colours are
    drawn in their pairs' shapes. The saved file has the cue columns, and what the page wrote about the cue interval
    (cue_drawn, cue_ms) agrees with what the watcher saw;
  * two with the driver of the SFT pages (online/sft_calib_browser_test.js, unchanged, --dir=sft_retrocue): one long
    enough for both fits to run in the browser, so that part 3 is built from this session's own levels and the
    converter writes its three files; one with Pavlovia's plugin against a stand-in server, Prolific's parameters, and
    full screen left during a probe and during a study (void probes, an upload after every probe, nobody sent anywhere
    while the plan has no completion code).

Not covered: that the noise of the cue is heard (the page is asked to play the file; nothing listens), and how the
shapes and the two noise kinds look and sound to a person.
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "online"))
import make_sft_retrocue_stimuli as G2  # noqa: E402
import pavlovia_to_sft_calib_csv as C  # noqa: E402
import pavlovia_to_sft_retrocue_csv as X  # noqa: E402

HERE = os.path.join(ROOT, "online", "sft_retrocue")
PLAN = json.load(open(os.path.join(HERE, "conditions.json"), encoding="utf-8"))
SHORT = "maxtrials=1&maxsets=1&skipcheck=1&order_seed=5&speed=8&levels=41.7,18.6,3.3,1.2"
GREY = "rgb(128, 128, 128)"

WATCHER = r"""
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const fs = require("fs");
const [dir, out, query] = process.argv.slice(2);
const freePort = () => new Promise((ok, no) => { const s = require("net").createServer(); s.on("error", no); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => ok(p)); }); });
(async () => {
  const PORT = await freePort();
  const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1"], { cwd: dir, stdio: "ignore" });
  await new Promise(r => setTimeout(r, 1200));
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required", "--window-size=1366,768"] });
  const ctx = await browser.newContext({ viewport: null });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", e => { errors.push(e.message); console.log("PAGE ERROR:", e.message); });
  await page.route("**/lib.pavlovia.org/**", r => r.abort());
  await page.goto(`http://127.0.0.1:${PORT}/index.html?${query}`);
  // what is on the screen now, read from outside the page's own program: the element, its size, place, colour and outline
  const look = () => page.evaluate(() => {
    const j = window.jsPsychInstance; if (!j) return null;
    const cur = j.getCurrentTrial(); if (!cur) return null;
    const box = id => { const el = document.getElementById(id); if (!el) return null; const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
      return { shape: el.dataset.shape, w: el.offsetWidth, h: el.offsetHeight, dx: Math.round(r.left + r.width / 2 - window.innerWidth / 2),
               bg: cs.backgroundColor, radius: cs.borderRadius, transform: cs.transform, visible: cs.visibility !== "hidden" }; };
    return { i: j.getProgress().current_trial_global, choices: Array.isArray(cur.choices) ? cur.choices : null, data: cur.data || {}, probe: window.__probe || null,
             fsgate: window.__fsgate || null, cue: window.__cue || null, cueBox: box("cue-shape"), probeBox: box("probe-patch"), left: box("study-left"), right: box("study-right"),
             fix: !!document.querySelector(".fixmark") };
  }).catch(() => null);
  const seen = { cues: [], probes: [], study: [] };
  let last = -1, gated = false, cue = null, probe = null, lastStudy = -1;
  for (;;) {
    if (await page.$("#jspsych-data")) break;
    const st = await look();
    if (st) {
      if (st.fsgate && !gated) { gated = true; await page.mouse.click(st.fsgate.x, st.fsgate.y); }
      if (st.cue) {
        if (!cue || cue.i !== st.i) { cue = { i: st.i, type: st.cue.type, box: st.cueBox, fix: st.fix, probe_patch: !!st.probeBox, t0: Date.now(), t1: Date.now() }; seen.cues.push(cue); }
        else cue.t1 = Date.now();
      }
      if ((st.left || st.right) && st.i !== lastStudy) { lastStudy = st.i; seen.study.push(Object.assign({ side: st.left ? "left" : "right" }, st.left || st.right)); }
      if (st.probe) {
        const id = `${st.probe.phase}_${st.probe.dim}_${st.probe.row}`;
        if (!probe || probe.id !== id) { probe = { id, phase: st.probe.phase, cue_type: st.probe.cue_type || "", box: null, cue_still_there: !!st.cueBox, at: Date.now(), answered: false }; if (probe.phase === "dfp") seen.probes.push(probe); }
        if (!probe.box && st.probeBox) probe.box = st.probeBox;
        if (!probe.answered && Date.now() - probe.at > 250) { probe.answered = true; await page.keyboard.press(st.probe.answer_same === 1 ? "y" : "n"); }
      } else if (st.choices && st.i !== last) {
        last = st.i;
        if (st.choices.includes(" ")) await page.keyboard.press("Space");
        else if (st.data.task === "screen") await page.keyboard.press("y");
      }
    }
    await page.waitForTimeout(20);
  }
  fs.writeFileSync(out, await page.textContent("#jspsych-data"));
  fs.writeFileSync(out + ".seen.json", JSON.stringify(seen));
  console.log(`done: ${seen.cues.length} cue intervals, ${seen.probes.length} probes of part 3; page errors: ${errors.length}`);
  await browser.close(); server.kill();
  if (errors.length) process.exit(1);
})().catch(e => { console.error(e); process.exit(1); });
"""


def need_node():
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("node with Playwright is not installed: the page cannot be run here")


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def watch(tmp, folder, query=SHORT):
    need_node()
    script, raw = tmp / "watcher.js", tmp / "session.csv"
    script.write_text(WATCHER, encoding="utf-8")
    r = subprocess.run(["node", str(script), str(folder), str(raw), query], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "page errors: 0" in r.stdout, r.stdout + r.stderr
    return dict(raw=raw, rows=read(raw), seen=json.load(open(str(raw) + ".seen.json", encoding="utf-8")))


def drive(tmp, query, opt=None):
    need_node()
    raw = tmp / "session.csv"
    cmd = ["node", os.path.join(ROOT, "online", "sft_calib_browser_test.js"), str(raw), query, "--dir=sft_retrocue"] + ([f"--opt={json.dumps(opt)}"] if opt else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "page errors: 0" in r.stdout, r.stdout + r.stderr
    return raw, read(raw)


@pytest.fixture(scope="module")
def studied(tmp_path_factory):
    return dict(watch(tmp_path_factory.mktemp("as_studied"), HERE), plan=PLAN, folder=HERE)


@pytest.fixture(scope="module")
def neutral(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("neutral")
    folder = tmp / "sft_retrocue"
    plan = G2.build(out=str(folder), probe_form="neutral", quiet=True)
    return dict(watch(tmp, folder), plan=plan, folder=str(folder))


def rgb(hexcode):
    return "rgb({}, {}, {})".format(*(int(hexcode[k:k + 2], 16) for k in (1, 3, 5)))


def outline(box):
    """square / circle / diamond, from the element's computed style (not from the name the page gave it)."""
    if box["radius"] == "50%":
        return "circle"
    return "diamond" if box["transform"].startswith("matrix(0.707") else ("square" if box["transform"] == "none" and box["radius"] == "0px" else "?")


def check_screens(s):
    rows, seen, plan = s["rows"], s["seen"], s["plan"]
    form = plan["retrocue"]["probe_form"]
    dfp = [r for r in rows if r["task"] == "sft_dfp"]
    assert len(dfp) == 32 == len(seen["cues"]) == len(seen["probes"]) and {r["block"] for r in dfp} == {"0", "1"}
    sets = {(st["block"], st["set"]): st for st in plan["dfp"]["sets"]}
    for r, cue, probe in zip(dfp, seen["cues"], seen["probes"]):
        st = sets[(int(r["block"]), int(r["set"]))]
        q = next(x for x in st["probes"] if x["probe"] == int(r["plan_probe"]))
        assert (cue["type"], probe["cue_type"]) == (q["cue_type"], q["cue_type"]) == (r["cue_type"],) * 2
        # ---- the cue interval, as seen from outside ----
        assert not cue["probe_patch"]                                        # the probe is not on the screen yet
        if q["cue_type"] == "none":
            assert cue["box"] is None and cue["fix"] and r["cue_drawn"] == "fixation"      # the cross, no shape
            assert (r["cue_pair"], r["cue_shape"], r["cue_kind"], r["cue_file"], r["snd_seed_cue"]) == ("",) * 5
        else:
            b = cue["box"]
            assert b is not None and not cue["fix"] and b["visible"]
            assert (b["shape"], outline(b)) == (q["cue_shape"],) * 2 == (r["cue_shape"], r["cue_drawn"])
            assert (b["w"], b["h"], b["bg"]) == (100, 100, GREY) and abs(b["dx"]) <= 12       # a grey 100 px shape on the centre
            pair = q["probed_pair"] if q["cue_type"] == "valid" else 3 - q["probed_pair"]
            assert (int(r["cue_pair"]), r["cue_shape"], r["cue_kind"]) == (pair, st[f"shape{pair}"], st[f"kind{pair}"])     # shape and noise kind of ONE pair
            assert r["cue_file"] == q["cue_file"] != "" and r["snd_seed_cue"] == q["snd_seed_cue"]
        assert 950 <= float(r["cue_ms"]) <= 1100 and 700 <= cue["t1"] - cue["t0"] <= 1150       # ?speed=8 does not shorten it; the watcher looks every ~30 ms
        # ---- the probe ----
        b = probe["box"]
        assert b is not None and not probe["cue_still_there"]
        want = (st[f"shape{q['probed_pair']}"], st[f"kind{q['probed_pair']}"]) if form == "as_studied" else ("diamond", "steady")
        assert (b["shape"], outline(b)) == (want[0],) * 2 and (r["probe_shape"], r["probe_kind"]) == want
        assert (b["w"], b["h"]) == (100, 100) and abs(b["dx"]) <= 12 and b["bg"] == rgb(r["targetCol"])
        assert (r["procedure"], r["probe_form"], float(r["cue_dur"]), int(r["probed_pair"])) == ("retro_cue", form, plan["retrocue"]["cue_dur_s"], q["probed_pair"])
        assert (r["shape1"], r["shape2"], r["kind1"], r["kind2"]) == (st["shape1"], st["shape2"], st["kind1"], st["kind2"])
    assert {r["cue_type"] for r in dfp} == {"valid", "invalid", "none"}
    # ---- the study: colour 1 on the left in pair 1's shape, colour 2 on the right in pair 2's ----
    order = list(dict.fromkeys((int(r["block"]), int(r["set"])) for r in dfp))
    assert [x["side"] for x in seen["study"]] == ["left", "right"] * len(order)
    for k, key in enumerate(order):
        st, (left, right) = sets[key], seen["study"][2 * k:2 * k + 2]
        assert (left["shape"], outline(left), left["bg"]) == (st["shape1"], st["shape1"], rgb(st["color1_target"]))
        assert (right["shape"], outline(right), right["bg"]) == (st["shape2"], st["shape2"], rgb(st["color2_target"]))
        assert (left["dx"], right["dx"]) == (-200, 200) or (abs(left["dx"] + 200) <= 12 and abs(right["dx"] - 200) <= 12)
    # the calibration has no cue and squares only: its rows carry none of the cue columns' values
    assert all(r["cue_type"] == "" and r["procedure"] == "" for r in rows if r["task"] == "sft_calib")
    return dfp


def test_the_cue_screen_is_drawn_for_valid_and_invalid_and_absent_for_none(studied):
    dfp = check_screens(studied)
    assert {r["probe_shape"] for r in dfp} == {"square", "circle"} and {r["probe_kind"] for r in dfp} == {"steady", "pulsing"}
    assert {r["design"] for r in studied["rows"]} == {"sft_retrocue"} and {r["version"] for r in studied["rows"]} == {str(PLAN["version"])}


def test_the_neutral_probe_form_draws_a_diamond_in_steady_noise(neutral):
    dfp = check_screens(neutral)
    assert {(r["probe_shape"], r["probe_kind"]) for r in dfp} == {("diamond", "steady")}
    assert {r["cue_shape"] for r in dfp} == {"", "square", "circle"}        # the cue keeps the pairs' shapes


@pytest.mark.parametrize("which", ["studied", "neutral"])
def test_the_saved_file_converts_with_the_cue_columns(which, request, tmp_path, monkeypatch):
    s = request.getfixturevalue(which)
    monkeypatch.setattr(X, "ROOT", str(tmp_path))
    X.convert(str(s["raw"]), "RB01", plan_dir=s["folder"])                  # refuses the file if any row is not what the plan gives
    out = tmp_path / "data"
    assert sorted(os.listdir(out)) == ["RB01_retrocue_calib_browser.json", "RB01_retrocue_calib_trials.csv", "RB01_retrocue_main_online.csv"]
    main = read(out / "RB01_retrocue_main_online.csv")
    assert len(main) == 32 and list(main[0]) == C.MAIN_COLS + X.CUE_COLS
    assert {r["probe_form"] for r in main} == {s["plan"]["retrocue"]["probe_form"]} and all(r["cue_drawn"] == (r["cue_shape"] or "fixation") for r in main)
    assert all(r["correct"] == "1" for r in main)                           # the watcher answered every probe correctly, whatever the cue
    if which == "neutral":                                                  # a file of the other build is not this project's plan
        with pytest.raises(SystemExit, match="do not match"):
            X.convert(str(s["raw"]), "RB02")


def test_both_fits_run_and_part_3_is_built_from_this_sessions_levels(tmp_path, monkeypatch):
    raw, rows = drive(tmp_path, "maxtrials=14&maxsets=1&skipcheck=1&order_seed=5&speed=8")
    fits = {r["dim"]: r for r in rows if r["task"] == "sft_fit"}
    assert list(fits) == ["colour", "audio"] and {f["source"] for f in fits.values()} == {"fit"}
    dfp = [r for r in rows if r["task"] == "sft_dfp"]
    want = (float(fits["colour"]["high"]), float(fits["colour"]["low"]), float(fits["audio"]["high"]), float(fits["audio"]["low"]))
    assert len(dfp) == 32 and {(float(r["dfp_de_h"]), float(r["dfp_de_l"]), float(r["dfp_dp_h"]), float(r["dfp_dp_l"])) for r in dfp} == {want}
    assert {r["levels_source"] for r in dfp} == {"colour fit; sound fit"}
    assert all(r["cue_drawn"] == (r["cue_shape"] or "fixation") and 950 <= float(r["cue_ms"]) <= 1100 for r in dfp)
    assert all(r["fullscreen"] == "1" and r["void"] == "" for r in dfp)
    monkeypatch.setattr(X, "ROOT", str(tmp_path))
    X.convert(str(raw), "RB03")
    calib = json.load(open(tmp_path / "data" / "RB03_retrocue_calib_browser.json", encoding="utf-8"))
    assert calib["info"]["design"] == "sft_retrocue" and (calib["colour"]["high"], calib["colour"]["low"], calib["audio"]["high"]) == want[:3]
    assert len(read(tmp_path / "data" / "RB03_retrocue_calib_trials.csv")) == 28 and len(read(tmp_path / "data" / "RB03_retrocue_main_online.csv")) == 32


def test_void_probes_uploads_after_every_probe_and_prolific(tmp_path, monkeypatch):
    # probes 1-12 are the two calibrations (3 warm-up + 3 calibration trials each); 13-28 the practice set, 29-44 the set
    raw, rows = drive(tmp_path, "maxtrials=3&maxsets=1&skipcheck=1&order_seed=5&speed=8", opt=dict(fsexit=[14], fsexit_study=[2], pavlovia="running", prolific=True))
    dfp = [r for r in rows if r["task"] == "sft_dfp"]
    assert len(dfp) == 32
    assert [(k + 1, r["void"], r["void_study"]) for k, r in enumerate(dfp[:16]) if r["void"]] == [(2, "fullscreen", "0")]       # full screen left during that probe
    assert {(r["void"], r["void_study"]) for r in dfp[16:]} == {("fullscreen", "1")}                                             # ... and during the study of the second set
    up = json.load(open(str(raw) + ".uploads.json", encoding="utf-8"))
    trials = [u for u in up["uploads"] if u["key"].endswith("_trials.csv")]
    final = [u for u in up["uploads"] if not u["key"].endswith("_trials.csv")]
    assert (up["opened"], up["closed"]) == (1, True) and len(trials) == 12 + 32 + 2 and len({u["key"] for u in trials}) == 1      # every probe and the two fits, one name
    assert len(final) == 1 and final[0]["key"].startswith(f"sft_retrocue_{rows[0]['participant']}_SESSION_")
    part = read(str(raw).replace(".csv", "_trials.csv"))
    assert [r["task"] for r in part] == [r["task"] for r in rows if r["task"] and r["task"] != "saving"]
    assert [r["cue_type"] for r in part if r["task"] == "sft_dfp"] == [r["cue_type"] for r in dfp]                              # the cue columns are in what is sent trial by trial
    pro = json.load(open(str(raw) + ".prolific.json", encoding="utf-8"))
    assert PLAN["prolific"]["completion_code"] == "" and pro["url"] is None and "Your Prolific ID has been recorded" in pro["end_text"]
    assert {r["prolific_pid"] for r in rows} == {"5f0000000000000000000abc"}
    monkeypatch.setattr(X, "ROOT", str(tmp_path))
    X.convert(str(raw).replace(".csv", "_trials.csv"), "RB04")              # the per-trial file converts like a complete one
    main = read(tmp_path / "data" / "RB04_retrocue_main_online.csv")
    assert sum(r["void"] == "fullscreen" for r in main) == 17 and sum(r["void_study"] == "1" for r in main) == 16
