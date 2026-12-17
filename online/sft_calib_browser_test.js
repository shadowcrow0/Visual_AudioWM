/* Drives one of the two online SFT projects in headless Chromium from start to finish and saves the data file the page offers.
 *
 *   node online/sft_calib_browser_test.js [out.csv] [extra query, e.g. "maxtrials=4&skipcheck=1"] [answers.json] [--dir=sft_main] [--opt='{...}']
 *
 * --dir: the project folder, sft_calib (default: the adaptive procedure only) or sft_main (with the main task).
 * The port is a free one the system gives, so two runs can go at the same time.
 *
 * Serves the folder on localhost, clicks the full-screen button, answers the yes/no questions and the headphone check
 * from the plan, and answers every probe. Without answers.json: the right key 300 ms after the probe starts, except that
 * every 7th probe is answered wrongly and every 25th is left unanswered. With answers.json (online/sft_calib_robot.py):
 * the lab's simulated participant, each key at its own time, so that the converted file can be fitted and compared with
 * the curve that produced it.
 *
 * --opt (plan version 6), a JSON object:
 *   "fsexit": [3, 9]     leaves full screen when the 3rd and the 9th probe start, then clicks the cover's button to go
 *                        back and answers (the trial must come out void);
 *   "fsexit_study": [2]  leaves full screen while the 2nd set of part 3 is being studied (all 16 probes of that set must come out void);
 *   "zoom": [5]          changes the device pixel ratio (what a browser zoom does) at the 5th probe for 1.5 s;
 *   "pavlovia": "running" | "pilot"   loads Pavlovia's real plugin (tests/fixtures/, a copy of the file the page takes from
 *                        lib.pavlovia.org) and answers its requests with a stand-in server: config.json, open session,
 *                        results, close session. Every upload is kept: <out>.uploads.json lists key, bytes and rows of
 *                        each, <out without .csv>_trials.csv is the last per-trial upload, <out> the complete file the
 *                        plugin sends at the end. "failuploads": [2, 3] makes the stand-in refuse the 2nd and 3rd upload;
 *   "prolific": true | "CODE"   the link carries Prolific's three parameters (made-up values). With a string, the plan
 *                        the page receives has that completion code (the files are not touched). Requests to
 *                        app.prolific.com are answered by a stand-in page; <out>.prolific.json says where the page went
 *                        at the end ({"url": null} if it went nowhere) and whether the browser asked before leaving;
 *   "answer_no": "night_light_off"    answers "n" to that question: the session must end there.
 * Needs the Playwright that ships with the dev container; not part of the experiment. */
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const fs = require("fs"), path = require("path");
const argv = process.argv.slice(2).filter(a => !a.startsWith("--dir=") && !a.startsWith("--opt="));
const dirArg = process.argv.find(a => a.startsWith("--dir=")), optArg = process.argv.find(a => a.startsWith("--opt="));
const out = argv[0] || "sft_calib_browser_test.csv";
const answers = argv[2] ? JSON.parse(fs.readFileSync(argv[2], "utf8")) : null;
const project = dirArg ? dirArg.slice(6) : "sft_calib";
const dir = path.join(__dirname, project);
const OPT = Object.assign({ fsexit: [], fsexit_study: [], zoom: [], pavlovia: null, failuploads: [], prolific: false, answer_no: null }, optArg ? JSON.parse(optArg.slice(6)) : {});
const PRO = { PROLIFIC_PID: "5f0000000000000000000abc", STUDY_ID: "6a0000000000000000000def", SESSION_ID: "0x1234567890abcdef" };   // made up, in Prolific's shapes
const query = [argv[1] || "", OPT.prolific ? Object.entries(PRO).map(([k, v]) => `${k}=${v}`).join("&") : ""].filter(Boolean).join("&");
const extra = query ? "?" + query : "";
const freePort = () => new Promise((ok, no) => { const s = require("net").createServer(); s.on("error", no); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => ok(p)); }); });

(async () => {
  const PORT = await freePort();
  const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1"], { cwd: dir, stdio: "ignore" });
  await new Promise(r => setTimeout(r, 1200));
  // A real window size, not an emulated viewport: in full screen an emulated viewport keeps its size while the window's
  // outer size becomes the headless default (800 x 600), which the page would rightly read as a zoom of 78 %.
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required", "--window-size=1366,768"] });
  const ctx = await browser.newContext({ viewport: null });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", e => { errors.push(e.message); console.log("PAGE ERROR:", e.message); });
  const t0 = Date.now();
  const PAV = OPT.pavlovia ? { uploads: [], opened: 0, closed: null, last: {} } : null;
  if (!PAV) await page.route("**/lib.pavlovia.org/**", r => r.abort());      // no Pavlovia here: the page falls back to local mode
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
    await page.route("**/config.json", r => r.fulfill({ contentType: "application/json", body: JSON.stringify({ experiment: { name: project, fullpath: "LoraC/" + project }, pavlovia: { URL: "https://pavlovia.org/" }, gitlab: { projectId: 111111 } }) }));
    await page.route("https://pavlovia.org/**", async r => {
      const q = r.request(), m = q.method(), u = q.url();
      if (m === "OPTIONS") return r.fulfill({ status: 204, headers: cors });
      if (m === "POST" && /\/experiments\/111111\/sessions$/.test(u)) { PAV.opened++; return json(r, { token: "TESTTOKEN", experiment: { status2: OPT.pavlovia === "pilot" ? "PILOTING" : "RUNNING", saveFormat: "CSV", saveIncompleteResults: false, license: "", runMode: "" } }); }
      if (m === "POST" && /\/sessions\/TESTTOKEN\/results$/.test(u)) {
        const n = PAV.uploads.length + 1, ct = q.headers()["content-type"] || "", buf = q.postDataBuffer();
        const key = field(buf, ct, "key"), value = field(buf, ct, "value") || "";
        const refused = OPT.failuploads.includes(n);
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
  // Prolific: where the page goes at the end, and whether the browser asked "leave this page?" on the way
  const GONE = { url: null, asked: 0 };
  page.on("dialog", d => { GONE.asked++; d.accept().catch(() => {}); });
  await page.route("https://app.prolific.com/**", r => { GONE.url = r.request().url(); return r.fulfill({ contentType: "text/html", body: "<p id='prolific-standin'>Prolific stand-in</p>" }); });
  if (typeof OPT.prolific === "string") await page.route("**/conditions.json", r => {
    const plan = JSON.parse(fs.readFileSync(path.join(dir, "conditions.json"), "utf8")); plan.prolific = { completion_code: OPT.prolific };
    return r.fulfill({ contentType: "application/json", body: JSON.stringify(plan) });
  });
  await page.goto(`http://127.0.0.1:${PORT}/index.html${extra}`);

  const cdp = await ctx.newCDPSession(page);
  let last = -1, lastProbe = "", probes = 0, gated = false, covers = 0, fsExits = 0, zooms = 0, lastStudy = "", studies = 0;
  for (;;) {
    if (await page.$("#jspsych-data")) break;
    if (PAV && PAV.closed) { await page.waitForTimeout(300); break; }        // with Pavlovia the plugin sends the file and closes the session
    if (await page.$("#fs-back")) { covers++; await page.click("#fs-back"); await page.waitForTimeout(400); continue; }   // the cover: back to full screen
    const st = await page.evaluate(() => {
      const j = window.jsPsychInstance; if (!j) return null;
      const cur = j.getCurrentTrial(); if (!cur) return null;
      return { i: j.getProgress().current_trial_global, choices: Array.isArray(cur.choices) ? cur.choices : null, data: cur.data || {}, probe: window.__probe || null, fsgate: window.__fsgate || null, study: window.__study || null };
    }).catch(() => null);
    if (st && st.fsgate && !gated) {                                         // the full-screen button
      gated = true;
      await page.mouse.click(st.fsgate.x, st.fsgate.y);
    } else if (st && st.study && st.study !== lastStudy) {                   // a set of part 3 is being studied
      lastStudy = st.study; studies++;
      if (OPT.fsexit_study.includes(studies)) {
        fsExits++; await page.waitForTimeout(150); await page.evaluate(() => document.exitFullscreen()); await page.waitForTimeout(600);
        if (await page.$("#fs-back")) { covers++; await page.click("#fs-back"); await page.waitForTimeout(500); }
      }
    } else if (st && st.probe) {
      const id = `${st.probe.phase}_${st.probe.dim}_${st.probe.row}`;
      if (id !== lastProbe) {
        lastProbe = id; probes++;
        const seen = Date.now();
        if (OPT.fsexit.includes(probes)) {                                   // leaves full screen, comes back through the cover's button
          fsExits++; await page.evaluate(() => document.exitFullscreen()); await page.waitForTimeout(600);
          if (await page.$("#fs-back")) { covers++; await page.click("#fs-back"); await page.waitForTimeout(500); }
        }
        if (OPT.zoom.includes(probes)) {                                     // what a browser zoom does to the page: another device pixel ratio
          zooms++;
          const vp = await page.evaluate(() => [window.innerWidth, window.innerHeight]);
          await cdp.send("Emulation.setDeviceMetricsOverride", { width: vp[0], height: vp[1], deviceScaleFactor: 1.25, mobile: false });
          await page.waitForTimeout(1200);
          await cdp.send("Emulation.clearDeviceMetricsOverride");
          await page.waitForTimeout(600);
        }
        if (answers && answers[id]) {                 // part 3 (the double-factorial sets) has no entry: it gets the default answers below
          const a = answers[id];
          if (a.rt_ms < 2950) { await page.waitForTimeout(Math.max(0, a.rt_ms - (Date.now() - seen))); await page.keyboard.press(a.key); }
        } else if (probes % 25 !== 0) {
          const right = st.probe.answer_same === 1 ? "y" : "n", wrong = right === "y" ? "n" : "y";
          await page.waitForTimeout(Math.max(0, 300 - (Date.now() - seen))); await page.keyboard.press(probes % 7 === 0 ? wrong : right);
        }
        if (probes % 40 === 0) console.log(`  ${probes} probes, ${((Date.now() - t0) / 60000).toFixed(1)} min`);
      }
    } else if (st && st.choices && st.i !== last) {
      last = st.i;
      if (st.choices.includes(" ")) await page.keyboard.press("Space");
      else if (st.data && st.data.task === "screen") await page.keyboard.press(st.data.question === OPT.answer_no ? "n" : "y");     // the requirement questions
      else if (st.choices.includes("1")) await page.keyboard.press(String(st.data.answer));
    }
    await page.waitForTimeout(25);
  }
  let csv = (await page.$("#jspsych-data")) ? await page.textContent("#jspsych-data") : "";
  const endText = await page.evaluate(() => document.body.innerText.replace(/\s+/g, " ").trim().slice(0, 400)).catch(() => "");
  const fin = await page.evaluate(() => {
    const j = window.jsPsychInstance; if (!j) return null;
    const d = j.data.get().values().filter(r => r.task === "sft_calib" || r.task === "sft_dfp"), f = d[d.length - 1] || {};
    return { n: d.length, voids: d.filter(r => r.void).length, fs: [f.fs_exits, f.zoom_events, d.filter(r => r.fullscreen === 1).length, f.viewport_w, f.viewport_h, f.device_pixel_ratio], save: [f.save_ok, f.save_fail], pid: window.__pid };
  }).catch(() => null);
  if (PAV) {
    const keys = Object.keys(PAV.last), trialsKey = keys.find(k => /_trials\.csv$/.test(k)), finalKey = keys.find(k => !/_trials\.csv$/.test(k));
    csv = finalKey ? PAV.last[finalKey] : csv;
    if (!finalKey && PAV.download) { csv = fs.readFileSync(await PAV.download.path, "utf8"); console.log("offered for download:", PAV.download.name); }
    fs.writeFileSync(out + ".uploads.json", JSON.stringify({ opened: PAV.opened, closed: PAV.closed, download: PAV.download ? PAV.download.name : null, trials_key: trialsKey || null, final_key: finalKey || null, uploads: PAV.uploads }, null, 1));
    if (trialsKey) fs.writeFileSync(out.replace(/\.csv$/, "") + "_trials.csv", PAV.last[trialsKey]);   // named as on the server: ..._trials.csv
    const tr = PAV.uploads.filter(u => /_trials\.csv$/.test(u.key));
    console.log(`pavlovia stand-in (${OPT.pavlovia}): session opened ${PAV.opened}x, closed ${PAV.closed}; ${tr.length} per-trial uploads under ${new Set(tr.map(u => u.key)).size} name(s)` +
                ` (${tr.filter(u => u.refused).length} refused on purpose), largest ${Math.max(0, ...tr.map(u => u.bytes))} bytes, ${tr.reduce((a, u) => a + u.bytes, 0)} bytes in all; complete file: ${finalKey || "none (pilot: offered for download)"}`);
  }
  fs.writeFileSync(out, csv);
  if (OPT.prolific) {                                                        // the page leaves a few seconds after the end; wait for that
    for (let k = 0; k < 80 && !GONE.url; k++) await page.waitForTimeout(100);
    if (GONE.url) await page.waitForSelector("#prolific-standin", { timeout: 5000 }).catch(() => {});
    fs.writeFileSync(out + ".prolific.json", JSON.stringify(Object.assign({ sent: PRO, end_text: endText }, GONE), null, 1));
    console.log(`prolific: the page went to ${GONE.url || "nowhere"}; the browser asked before leaving ${GONE.asked}x`);
  }
  console.log(`done: ${probes} probes, ${((Date.now() - t0) / 60000).toFixed(1)} min, page id ${fin ? fin.pid : "?"}, ${csv.length} bytes -> ${out}; page errors: ${errors.length}`);
  if (fin && fin.n) console.log(`full screen left ${fin.fs[0]}x (driver: ${fsExits}), zoom seen ${fin.fs[1]}x (driver: ${zooms}), void probes ${fin.voids}, covers clicked ${covers} | ` +
                                `${fin.fs[2]} of ${fin.n} probes in full screen, viewport ${fin.fs[3]}x${fin.fs[4]}, pixel ratio ${fin.fs[5]} | uploads before the last probe: ${fin.save[0]} ok, ${fin.save[1]} failed`);
  if (!csv || !fin || !fin.n) console.log("ended with:", endText);
  await browser.close(); server.kill();
  if (errors.length) process.exit(1);
})().catch(e => { console.error(e); process.exit(1); });
