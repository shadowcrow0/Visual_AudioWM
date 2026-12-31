/* Drives online/grt_calib/ in headless Chromium from start to finish with a SIMULATED OBSERVER and saves the data file.
 *
 *   node online/grt_calib_browser_test.js [out.csv] [extra query] [observer json] [screenshot dir]
 *   node online/grt_calib_browser_test.js short.csv "maxtrials=6&speed=8&order_seed=7"
 *   node online/grt_calib_browser_test.js full.csv "order_seed=11" '{"col":[2.0,4.0],"snd":[-1.5,3.0],"lapse":0.04,"seed":3}'
 *
 * The observer answers the calibrated dimension only, the way the Psi model describes a listener (AGRT.py:133):
 *   P(answer "pink" | colour x)  or  P(answer "[bi]" | sound x)  =  lapse/2 + (1 - lapse) * (1 - Phi((alpha - x) / beta))
 * with its own alpha (the point of 50 %) and beta per dimension. It then presses the key of one of the two options that
 * show that answer (they are content-identical in a calibration block). After a full-length run Psi's estimate should
 * land near the observer's alpha and beta; the script prints both. Default observer: colour (2.0, 4.0) dE00,
 * sound (-1.5, 3.0) dB, lapse 0.04. The answer is given with the mouse: the driver clicks the start circle, waits "rt" ms
 * on the centre, moves to the option in "move" ms (12 steps on a straight line) and clicks it. "detour": the proportion
 * of trials on which it first goes 40 % of the way to ANOTHER option; "pause": the proportion on which it stops for 250 ms
 * half-way; "miss": the proportion on which it does not answer, so that the page's answer limit runs out; "letgo": the
 * proportion on which it lets the button go while the cue item is on; "latepress": the proportion on which it presses the
 * start circle 1.5 s late, so that the cue item has to wait (all default 0).
 * The start circle: the driver presses the left button on it when it appears, holds it while it moves to the option, lets
 * go there, and clicks the option to confirm. "earlyrelease": the proportion of trials on which it lets go 30 % of the way.
 * Version 4: the driver clicks the full-screen button, does the practice trials (always the right colour), and
 *   "fsexit": [3, 9]     leaves full screen when the start circle of the 3rd and 9th working-memory trial appears, then
 *                        clicks the cover's button to go back (the trial must come out void);
 *   "zoom": [5]          changes the device pixel ratio (what a browser zoom does) at the 5th trial for 1.5 s;
 *   "pavlovia": "running" | "pilot"   loads Pavlovia's real plugin (tests/fixtures/, a copy of the file the page takes from
 *                        lib.pavlovia.org) and answers its requests with a stand-in server: config.json, open session,
 *                        results, close session. Every upload is kept: <out>.uploads.json lists key, bytes and rows of
 *                        each, <out without .csv>_trials.csv is the last per-trial upload, <out> the complete file the plugin sends at
 *                        the end. "failuploads": [2, 3] makes the stand-in refuse the 2nd and 3rd upload.
 * Version 7:
 *   "prolific": true | "CODE"   the link carries Prolific's three parameters (made-up values). With a string, the plan
 *                        the page receives has that completion code (the files are not touched). Requests to
 *                        app.prolific.com are answered by a stand-in page; <out>.prolific.json says where the page went
 *                        at the end ({"url": null} if it went nowhere) and whether the browser asked before leaving.
 * It serves the folder itself on a free localhost port (a fixed port once turned out to be another study's test server:
 * the driver then ran that study's page), answers the headphone check from the plan, presses space on every text page, and
 * checks that a placeholder id in the link is replaced. With a screenshot dir it also saves pictures of the first
 * trial of each block (study, mask, cue frame, cue item, options, feedback).
 *
 *   node online/grt_calib_browser_test.js --failures
 *   node online/grt_calib_browser_test.js out.csv "maxtrials=6&speed=8" --dir=grt_nocue      the no-cue project (online/grt_nocue/):
 *        its response screen has four empty frames; opt_perm there is the item studied at each corner, so the
 *        simulated observer below answers it unchanged. --dir may stand anywhere on the command line.
 *   node online/grt_calib_browser_test.js out.csv "maxtrials=3&speed=8" --dir=grt_retrocue   the retro-cue project (online/grt_retrocue/):
 *        the calibration blocks are answered as above; its practice and main trials (phase "practice" / "main") are
 *        answered by "main": [p_correct, p_cued] (default [0.75, 0.6]): the corner of the probed item with probability
 *        p_correct; otherwise, on a trial with an invalid cue, the corner of the CUED item with probability p_cued; otherwise
 *        one of the remaining corners. The button is held on the start circle through the cue; "letgo" lets it go
 *        half-way through the cue.
 * What does the page show when an uploaded file is missing or damaged? (As online/calib_pilot_failure_test.js does for
 * that study.) Each case serves the folder with one file damaged; the page must stop with a message that names it:
 *   psi.js missing | a bundle missing | conditions.json cut short | a bundle swapped for another | js/jspsych.js cut short
 * Exit status 0 only if every case shows its message. The "bundle missing" case once showed the loading line for ever:
 * bundles that were still arriving redrew it over the message.
 * Needs the Playwright that ships with the dev container (require('playwright')); not part of the experiment. */
const { chromium } = require("playwright");
const http = require("http");
const fs = require("fs"), path = require("path");
const dirArg = process.argv.find(a => a.startsWith("--dir="));
const NAME = dirArg ? dirArg.slice(6) : "grt_calib";                         // the project folder: grt_calib (default) or grt_nocue
if (dirArg) process.argv.splice(process.argv.indexOf(dirArg), 1);
const Psi = require(`./${NAME}/psi.js`);
const out = process.argv[2] || "grt_calib_browser_test.csv";
const extra = process.argv[3] ? "&" + process.argv[3] : "";
const OBS = Object.assign({ col: [2.0, 4.0], snd: [-1.5, 3.0], lapse: 0.04, seed: 1, rt: 350, miss: 0, move: 300, detour: 0, pause: 0, letgo: 0, latepress: 0, earlyrelease: 0, main: [0.75, 0.6], fsexit: [], zoom: [], pavlovia: null, failuploads: [], prolific: false }, process.argv[4] ? JSON.parse(process.argv[4]) : {});
const SHOTS = process.argv[5] || null;
const dir = path.join(__dirname, NAME);
const speed = (/speed=([0-9.]+)/.exec(extra) || [0, 1])[1];

let a = OBS.seed >>> 0;                                                      // mulberry32, so a run can be repeated
const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const SLOT_KEY = ["o", "i", "k", "l"];                                       // slots in the page's order UR, UL, BL, BR (KEY_TO_SLOT, GRTv3_ada_EN.py:2443)

function answer(task) {
  if (task.phase === "practice" || task.phase === "main") {                  // grt_retrocue: a trial that is scored as a memory trial
    const at = it => task.opt_perm.indexOf(it), u = [rnd(), rnd(), rnd()];
    if (u[0] < OBS.main[0]) return at(task.target_item);
    if (task.cue_type === "invalid" && u[1] < OBS.main[1]) return at(task.cued_item);
    const rest = [0, 1, 2, 3].filter(it => it !== task.target_item && !(task.cue_type === "invalid" && it === task.cued_item));
    return at(rest[Math.floor(u[2] * rest.length)]);
  }
  const col = task.phase !== "adapt_snd", [alpha, beta] = col ? OBS.col : OBS.snd;     // practice trials are colour trials
  const r = rnd() < OBS.lapse / 2 + (1 - OBS.lapse) * (1 - Psi.normCdf((alpha - task.adapt_x) / beta)) ? 1 : 0;
  // r = 1 is "pink" (colour bit 1) in the colour block and "[bi]" (sound bit 0) in the sound block
  const fits = it => col ? (it & 1) === r : (it >> 1) === (r === 1 ? 0 : 1);
  const slots = [0, 1, 2, 3].filter(q => fits(task.opt_perm[q]));
  return slots[Math.floor(rnd() * slots.length)];                            // the slot (0..3 = UR, UL, BL, BR) to click
}

async function glide(page, from, to, ms, steps) {
  for (let i = 1; i <= steps; i++) {
    await page.mouse.move(from[0] + (to[0] - from[0]) * i / steps, from[1] + (to[1] - from[1]) * i / steps);
    await page.waitForTimeout(ms / steps);
  }
}

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".css": "text/css" };
function serve(damage) {                  // damage(rel, bytes): undefined = serve as is, null = not on the server, bytes = serve these instead
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(req.url.split("?")[0]).replace(/^\/+/, "") || "index.html";
    const file = path.join(dir, rel);
    if (!file.startsWith(dir + path.sep) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end("not found"); return; }
    const changed = damage ? damage(rel, fs.readFileSync(file)) : undefined;
    if (changed === null) { res.writeHead(404); res.end("not found"); return; }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream" });
    if (changed !== undefined) res.end(changed); else fs.createReadStream(file).pipe(res);
  });
  return new Promise(resolve => server.listen(0, "127.0.0.1", () => resolve(server)));
}

async function failures() {
  const other = fs.readFileSync(path.join(dir, "bundles", "stim_s2.json"));
  const CASES = [
    ["psi.js missing", (rel) => rel === "psi.js" ? null : undefined, /psi\.js/],
    ["a bundle missing", (rel) => rel === "bundles/stim_s3.json" ? null : undefined, /stim_s3\.json/],
    ["conditions.json cut short", (rel, b) => rel === "conditions.json" ? b.subarray(0, 20000) : undefined, /conditions\.json/],
    ["a bundle swapped for another", (rel) => rel === "bundles/stim_s3.json" ? other : undefined, /30 of the 379 sounds/],
    ["js/jspsych.js cut short, CDN unreachable", (rel, b) => rel === "js/jspsych.js" ? b.subarray(0, 20000) : undefined, /js\/jspsych\.js/],
  ];
  const browser = await chromium.launch();
  let bad = 0;
  for (const [name, damage, expect] of CASES) {
    const server = await serve(damage), page = await browser.newPage();
    await page.route("**/lib.pavlovia.org/**", r => r.abort()); await page.route("**/unpkg.com/**", r => r.abort());
    page.on("pageerror", () => {});                                         // fatal() throws on purpose
    await page.goto(`http://127.0.0.1:${server.address().port}/index.html?skipcheck=1`).catch(() => {});
    await page.waitForSelector(".fatal", { timeout: 60000 }).catch(() => {});
    await page.waitForTimeout(1500);                                         // the message must still be there once every other file has arrived
    const txt = (await page.$(".fatal")) ? (await page.textContent(".fatal")).replace(/\s+/g, " ").trim() : "(no message: " + (await page.textContent("body")).trim().slice(0, 80) + ")";
    const started = !!(await page.$("#jspsych-content"));
    const ok = expect.test(txt) && !started; bad += !ok;
    console.log(`${ok ? "ok " : "BAD"} ${name}: ${txt.slice(0, 200)}`);
    await page.close(); server.close();
  }
  await browser.close();
  process.exit(bad ? 1 : 0);
}

if (process.argv[2] === "--failures") failures().catch(e => { console.error(e); process.exit(1); });
else (async () => {
  const server = await serve(), PORT = server.address().port;
  // A real window size, not an emulated viewport: in full screen an emulated viewport keeps its size while the window's
  // outer size becomes the headless default (800 x 600), which the page would rightly read as a zoom of 78 %.
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required", "--window-size=1366,768"] });
  const ctx = await browser.newContext({ viewport: null });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", e => { errors.push(e.message); console.log("PAGE ERROR:", e.message); });
  const PAV = OBS.pavlovia ? { uploads: [], opened: 0, closed: null, last: {} } : null;
  if (!PAV) await page.route("**/lib.pavlovia.org/**", r => r.abort());     // no Pavlovia here: the page falls back to local mode
  else {
    // Pavlovia's own plugin, talking to a stand-in for the server. The shapes are the plugin's: it reads config.json,
    // POSTs .../sessions (answer: token and the experiment's status), POSTs .../sessions/<token>/results with a form
    // (key, value), and DELETEs .../sessions/<token> to close.
    const cors = { "access-control-allow-origin": "*", "access-control-allow-methods": "GET,POST,DELETE,OPTIONS", "access-control-allow-headers": "*" };
    const json = (r, obj, status) => r.fulfill({ status: status || 200, headers: cors, contentType: "application/json", body: JSON.stringify(obj) });
    const field = (buf, ctype, name) => {                                    // one field of a multipart form
      const b = /boundary=(.+)$/.exec(ctype)[1], parts = buf.toString("utf8").split("--" + b);
      const part = parts.find(x => x.includes(`name="${name}"`));
      return part === undefined ? null : part.slice(part.indexOf("\r\n\r\n") + 4).replace(/\r\n$/, "");
    };
    await page.route("**/lib.pavlovia.org/**", r => r.fulfill({ contentType: "text/javascript", body: fs.readFileSync(path.join(__dirname, "..", "tests", "fixtures", "jspsych-7-pavlovia-2022.1.1.js")) }));
    await page.route("**/config.json", r => r.fulfill({ contentType: "application/json", body: JSON.stringify({ experiment: { name: NAME, fullpath: "LoraC/" + NAME }, pavlovia: { URL: "https://pavlovia.org/" }, gitlab: { projectId: 547881 } }) }));
    await page.route("https://pavlovia.org/**", async r => {
      const q = r.request(), m = q.method(), u = q.url();
      if (m === "OPTIONS") return r.fulfill({ status: 204, headers: cors });
      if (m === "POST" && /\/experiments\/547881\/sessions$/.test(u)) { PAV.opened++; return json(r, { token: "TESTTOKEN", experiment: { status2: OBS.pavlovia === "pilot" ? "PILOTING" : "RUNNING", saveFormat: "CSV", saveIncompleteResults: false, license: "", runMode: "" } }); }
      if (m === "POST" && /\/sessions\/TESTTOKEN\/results$/.test(u)) {
        const n = PAV.uploads.length + 1, ct = q.headers()["content-type"] || "", buf = q.postDataBuffer();
        const key = field(buf, ct, "key"), value = field(buf, ct, "value") || "";
        const refused = OBS.failuploads.includes(n);
        PAV.uploads.push({ n, key, bytes: value.length, rows: value.split("\n").length - 1, refused, at_s: Math.round((Date.now() - t0) / 100) / 10 });
        if (refused) return json(r, { error: "stand-in server: refused on purpose" }, 500);
        PAV.last[key] = value;
        return json(r, {});
      }
      if (m === "DELETE" && /\/sessions\/TESTTOKEN$/.test(u)) { PAV.closed = true; return json(r, {}); }
      console.log("UNEXPECTED REQUEST to pavlovia.org:", m, u); return r.abort();
    });
    // in a pilot run the plugin does not upload: it offers the complete file as a download
    page.on("download", d => { PAV.download = { name: d.suggestedFilename(), path: d.path() }; });
  }
  const t0 = Date.now();
  // a placeholder id in the link must be replaced by a generated one, and nothing may be asked before the session
  const probe = await ctx.newPage(); await probe.route("**/lib.pavlovia.org/**", r => r.abort());
  await probe.goto(`http://127.0.0.1:${PORT}/index.html?participant=test&skipcheck=1&maxtrials=1`);
  await probe.waitForFunction(() => window.jsPsychInstance && document.querySelector("#jspsych-content"), null, { timeout: 120000 });
  const gen = await probe.evaluate(() => ({ pid: window.__pid, form: !!document.querySelector("form") }));
  console.log("placeholder id replaced:", /^P\d{8}_\d{6}$/.test(String(gen.pid)), gen.pid, "| form on the page:", gen.form);
  await probe.close();
  // Prolific: where the page goes at the end, and whether the browser asked "leave this page?" on the way
  const PRO = { PROLIFIC_PID: "5f0000000000000000000abc", STUDY_ID: "6a0000000000000000000def", SESSION_ID: "0x1234567890abcdef" };   // made up, in Prolific's shapes
  const GONE = { url: null, asked: 0 };
  page.on("dialog", d => { GONE.asked++; d.accept().catch(() => {}); });
  await page.route("https://app.prolific.com/**", r => { GONE.url = r.request().url(); return r.fulfill({ contentType: "text/html", body: "<p id='prolific-standin'>Prolific stand-in</p>" }); });
  if (typeof OBS.prolific === "string") await page.route("**/conditions.json", r => {
    const plan = JSON.parse(fs.readFileSync(path.join(dir, "conditions.json"), "utf8")); plan.prolific = { completion_code: OBS.prolific };
    return r.fulfill({ contentType: "application/json", body: JSON.stringify(plan) });
  });
  const pro = OBS.prolific ? "&" + Object.entries(PRO).map(([k, v]) => `${k}=${v}`).join("&") : "";
  await page.goto(`http://127.0.0.1:${PORT}/index.html?participant=BROWSERTEST${extra}${pro}`);

  const cdp = await ctx.newCDPSession(page);
  let fsExits = 0, zooms = 0, holds = 0, gated = false, covers = 0;
  let last = -1, lastTrial = null, lastGate = null, checked = false, held = false, wm = 0, shotBlock = null, missed = 0, detours = 0, pauses = 0, letgos = 0, latepresses = 0, earlies = 0;
  const shot = async (name) => { if (SHOTS) { fs.mkdirSync(SHOTS, { recursive: true }); await page.screenshot({ path: path.join(SHOTS, name + ".png") }); } };
  for (;;) {
    if (await page.$("#jspsych-data")) break;
    if (PAV && PAV.closed) { await page.waitForTimeout(300); break; }        // with Pavlovia the plugin sends the file and closes the session
    if (await page.$("#fs-back")) { covers++; await page.click("#fs-back"); await page.waitForTimeout(400); continue; }   // the cover: back to full screen
    if (await page.$(".fatal")) { console.log("FATAL SCREEN:", await page.textContent(".fatal")); break; }
    const st = await page.evaluate(() => {
      const j = window.jsPsychInstance; if (!j) return null;
      const cur = j.getCurrentTrial(); if (!cur) return null;
      return { i: j.getProgress().current_trial_global, choices: Array.isArray(cur.choices) ? cur.choices : null, data: cur.data || {},
               phase: cur.phase || null, n: cur.n === undefined ? null : cur.n, task: window.__task || null, stage: !!document.querySelector("#stage"),
               hold: window.__hold || null, mousecheck: window.__mousecheck || null, fsgate: window.__fsgate || null };
    }).catch(() => null);
    if (st && st.phase && st.stage && SHOTS && st.n === 0 && shotBlock !== st.phase) {        // first trial of a block: pictures at fixed delays
      shotBlock = st.phase;
      const at = [["1_study_first", 700], ["2_study_last", 3700], ["3_mask", 4470], ["4_cue_frame", 5000], ["5_cue_item", 6000]];
      let prev = 0;
      for (const [nm, ms] of at) { await page.waitForTimeout((ms - prev) / speed); prev = ms; await shot(`${st.phase}_${nm}`); }
      continue;
    }
    if (st && st.fsgate && !gated) {                                          // the full-screen button
      gated = true;
      if (SHOTS) await shot("page_fullscreen_gate");
      await page.mouse.click(st.fsgate.x, st.fsgate.y);
    } else if (st && st.mousecheck && !checked) {                                    // the one click that shows the pointer is a mouse
      checked = true;
      await page.mouse.move(st.mousecheck.x - 80, st.mousecheck.y + 40); await page.mouse.move(st.mousecheck.x, st.mousecheck.y);
      await page.mouse.click(st.mousecheck.x, st.mousecheck.y);
    } else if (st && st.hold && st.hold.trial_i !== lastGate) {               // the start circle: press and hold
      lastGate = st.hold.trial_i; held = true; holds++;
      if (OBS.fsexit.includes(holds)) {                                      // leaves full screen; the cover's button is clicked by the loop above
        fsExits++; await page.evaluate(() => document.exitFullscreen()); await page.waitForTimeout(700);
        if (SHOTS) await shot("cover_fullscreen_lost");
        await page.click("#fs-back"); covers++; await page.waitForTimeout(700);
      }
      if (OBS.zoom.includes(holds)) {                                        // what a browser zoom does to the page: another device pixel ratio
        zooms++;
        const vp = await page.evaluate(() => [window.innerWidth, window.innerHeight]);
        await cdp.send("Emulation.setDeviceMetricsOverride", { width: vp[0], height: vp[1], deviceScaleFactor: 1.25, mobile: false });
        await page.waitForTimeout(1500);
        if (SHOTS) await shot("cover_zoomed");
        await cdp.send("Emulation.clearDeviceMetricsOverride");
        await page.waitForTimeout(700);
      }
      const hw = [rnd(), rnd()];
      const late = hw[1] < OBS.latepress;
      if (late) { await page.waitForTimeout(2500 / speed); latepresses++; }
      await page.mouse.move(st.hold.x + 3, st.hold.y - 2);
      await page.mouse.down();
      if (SHOTS && lastGate % 72 === 0) await shot(`${st.hold.phase}_4b_start_circle_held`);
      // lets go while the cue item is on: half-way through it (it starts 1 s after the circle, or at the press if that came late)
      // (grt_retrocue: the cue starts as soon as the button is held)
      if (hw[0] < OBS.letgo) { await page.waitForTimeout((late || NAME === "grt_retrocue" ? 500 : 1500) / speed); await page.mouse.up(); held = false; letgos++; }
    } else if (st && st.task && st.task.trial_i !== lastTrial) {
      lastTrial = st.task.trial_i; wm++;
      if (SHOTS && st.task.block_trial === 1) await shot(`${st.task.phase}_6_options`);
      const q = answer(st.task);                                             // always drawn, so a miss does not shift the observer's random numbers
      const how = [rnd(), rnd(), rnd()];
      if (how[0] < OBS.miss) { missed++; if (held) { await page.mouse.up(); held = false; } }   // no answer: the page's answer limit has to end the trial
      else {
        const c = [st.task.centre[0] + 3, st.task.centre[1] - 2], to = st.task.slots[q];
        await page.waitForTimeout(OBS.rt / speed);
        let from = c;
        if (how[1] < OBS.detour) {                                           // first towards another option, then to the chosen one
          const o = st.task.slots[(q + 1) % 4], via = [c[0] + 0.4 * (o[0] - c[0]), c[1] + 0.4 * (o[1] - c[1])];
          await glide(page, c, via, 0.4 * OBS.move / speed, 6); from = via; detours++;
        }
        if (how[2] < OBS.pause) {
          const mid = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
          await glide(page, from, mid, 0.5 * OBS.move / speed, 6); await page.waitForTimeout(250); from = mid; pauses++;
        }
        if (rnd() < OBS.earlyrelease && held) {                              // lets the button go half-way, on no option
          const mid = [from[0] + 0.3 * (to[0] - from[0]), from[1] + 0.3 * (to[1] - from[1])];   // 30 % of the way: outside every option's frame
          await glide(page, from, mid, 0.3 * OBS.move / speed, 6); await page.mouse.up(); held = false; from = mid; earlies++;
        }
        await glide(page, from, to, OBS.move / speed, 12);
        if (held) { await page.mouse.up(); held = false; }                   // on the option: let go ...
        await page.waitForTimeout(60);
        await page.mouse.click(to[0], to[1]);                                // ... and click it to confirm
      }
      if (SHOTS && st.task.block_trial === 1) { await page.waitForTimeout(500 / speed); await shot(`${st.task.phase}_7_feedback`); }
      if (wm % 24 === 0) console.log(`  ${wm} trials, ${((Date.now() - t0) / 60000).toFixed(1)} min`);
    } else if (st && st.choices && st.i !== last) {
      last = st.i;
      if (SHOTS) await shot(`page_${String(st.i).padStart(3, "0")}`);
      if (st.choices.includes(" ")) await page.keyboard.press("Space");
      else if (st.choices.includes("y")) await page.keyboard.press("y");     // the two requirement questions
      else if (st.choices.includes("1")) await page.keyboard.press(String(st.data.answer));
    }
    await page.waitForTimeout(40);
  }
  let csv = (await page.$("#jspsych-data")) ? await page.textContent("#jspsych-data") : "";
  if (PAV) {
    const keys = Object.keys(PAV.last), trialsKey = keys.find(k => /_trials\.csv$/.test(k)), finalKey = keys.find(k => !/_trials\.csv$/.test(k));
    csv = finalKey ? PAV.last[finalKey] : csv;
    if (!finalKey && PAV.download) { csv = fs.readFileSync(await PAV.download.path, "utf8"); console.log("offered for download:", PAV.download.name); }
    fs.writeFileSync(out + ".uploads.json", JSON.stringify({ opened: PAV.opened, closed: PAV.closed, download: PAV.download ? PAV.download.name : null, trials_key: trialsKey || null, final_key: finalKey || null, uploads: PAV.uploads }, null, 1));
    if (trialsKey) fs.writeFileSync(out.replace(/\.csv$/, "") + "_trials.csv", PAV.last[trialsKey]);   // named as on the server: ..._trials.csv
    const tr = PAV.uploads.filter(u => /_trials\.csv$/.test(u.key));
    console.log(`pavlovia stand-in (${OBS.pavlovia}): session opened ${PAV.opened}x, closed ${PAV.closed}; ${tr.length} per-trial uploads under ${new Set(tr.map(u => u.key)).size} name(s)` +
                ` (${tr.filter(u => u.refused).length} refused on purpose), largest ${Math.max(0, ...tr.map(u => u.bytes))} bytes; complete file: ${finalKey || "none (pilot: offered for download)"}`);
  }
  fs.writeFileSync(out, csv);
  // grt_retrocue: the plan of the practice and the main blocks as the page drew it (window.__plan), for the tests
  const drawn = await page.evaluate(() => window.__plan ? { practice: window.__plan.practice, main: window.__plan.main } : null).catch(() => null);
  if (drawn) fs.writeFileSync(out + ".plan.json", JSON.stringify(drawn));
  const endText = await page.evaluate(() => document.body.innerText.replace(/\s+/g, " ").trim().slice(0, 400)).catch(() => "");
  const fin = await page.evaluate(() => {
    const d = window.jsPsychInstance.data.get().filter({ task: "wm" }).values();
    const lastOf = ph => d.filter(r => r.phase === ph).slice(-1)[0] || {};
    const f = d[d.length - 1] || {}, fl = lastOf("adapt_snd");               // the final levels are written with the last calibration trial
    const mem = d.filter(r => r.phase === "practice" || r.phase === "main");   // grt_retrocue: the trials after the calibration
    const tally = k => mem.reduce((o, r) => { o[r[k]] = (o[r[k]] || 0) + 1; return o; }, {});
    return { n: d.length, col: [lastOf("adapt_col").psi_alpha, lastOf("adapt_col").psi_beta], snd: [lastOf("adapt_snd").psi_alpha, lastOf("adapt_snd").psi_beta],
             final: [fl.final_colour_arc_lo, fl.final_colour_arc_hi, fl.final_snr_lo, fl.final_snr_hi], mem: mem.length ? { n: mem.length, cue: tally("cue_type"), outcome: tally("outcome"), played: [fl.main_snr_lo, fl.main_snr_hi] } : null, late: Math.max(...d.map(r => r.late_max_ms)), gap: Math.max(...d.map(r => r.frame_gap_max_ms)),
             noresp: d.filter(r => r.outcome === "noresp").length, voids: d.filter(r => r.outcome === "void").length, prac: d.filter(r => r.phase === "practice_mouse").length,
             fs: [f.fs_exits, f.zoom_events, d.filter(r => r.fullscreen === 1).length, f.viewport_w, f.viewport_h, f.device_pixel_ratio], save: [f.save_ok, f.save_fail], screen: [f.native_english, f.wired_headphones], ppd: f.px_per_deg, acc: [d.filter(r => r.phase === "adapt_col" && r.is_correct).length, d.filter(r => r.phase === "adapt_snd" && r.is_correct).length] };
  }).catch(() => null);
  const f2 = v => (typeof v === "number" ? v.toFixed(2) : String(v));
  console.log(`done: ${wm} working-memory trials (${missed} left unanswered on purpose, ${detours} with a detour, ${pauses} with a pause, ${letgos} button let go early, ${latepresses} pressed late, ${earlies} let go half-way), ${((Date.now() - t0) / 60000).toFixed(1)} min, ${csv.length} bytes -> ${out}; page errors: ${errors.length}`);
  if (fin) {
    console.log(`observer  colour alpha ${f2(OBS.col[0])} beta ${f2(OBS.col[1])} | sound alpha ${f2(OBS.snd[0])} beta ${f2(OBS.snd[1])} | lapse ${OBS.lapse}`);
    console.log(`Psi (page) colour alpha ${f2(fin.col[0])} beta ${f2(fin.col[1])} | sound alpha ${f2(fin.snd[0])} beta ${f2(fin.snd[1])}`);
    console.log(`final levels: colour arc ${f2(fin.final[0])} / ${f2(fin.final[1])} dE00, SNR ${f2(fin.final[2])} / ${f2(fin.final[3])} dB; correct ${fin.acc[0]} + ${fin.acc[1]} of ${fin.n}`);
    if (fin.mem) console.log(`after the calibration: ${fin.mem.n} practice + main trials at SNR ${f2(fin.mem.played[0])} / ${f2(fin.mem.played[1])} dB; kinds of trial ${JSON.stringify(fin.mem.cue)}; outcomes ${JSON.stringify(fin.mem.outcome)}`);
    console.log(`no response: ${fin.noresp} trials | native_english ${fin.screen[0]}, wired_headphones ${fin.screen[1]}`);
    console.log(`practice trials ${fin.prac} | full screen left ${fin.fs[0]}x (driver: ${fsExits}), zoom seen ${fin.fs[1]}x (driver: ${zooms}), void trials ${fin.voids}, covers clicked ${covers} | ` +
                `${fin.fs[2]} of ${fin.n} trials in full screen, viewport ${fin.fs[3]}x${fin.fs[4]}, pixel ratio ${fin.fs[5]} | uploads before the last trial: ${fin.save[0]} ok, ${fin.save[1]} failed`);
    console.log(`timing: latest visual onset ${f2(fin.late)} ms after plan, longest frame gap ${f2(fin.gap)} ms, ${f2(fin.ppd)} px/deg`);
  }
  if (OBS.prolific) {                                                        // the page leaves a few seconds after the end; wait for that
    for (let k = 0; k < 80 && !GONE.url; k++) await page.waitForTimeout(100);
    if (GONE.url) await page.waitForSelector("#prolific-standin", { timeout: 5000 }).catch(() => {});
    fs.writeFileSync(out + ".prolific.json", JSON.stringify(Object.assign({ sent: PRO, end_text: endText }, GONE), null, 1));
    console.log(`prolific: the page went to ${GONE.url || "nowhere"}; the browser asked before leaving ${GONE.asked}x`);
  }
  await browser.close(); server.close();
  process.exit(errors.length || !csv ? 1 : 0);
})().catch(e => { console.error(e); process.exit(1); });
