/* Drives one of the two online SFT projects in headless Chromium from start to finish and saves the data file the page offers.
 *
 *   node online/sft_calib_browser_test.js [out.csv] [extra query, e.g. "maxtrials=4&skipcheck=1"] [answers.json] [--dir=sft_main]
 *
 * --dir: the project folder, sft_calib (default: the adaptive procedure only) or sft_main (with the main task).
 * The port is a free one the system gives, so two runs can go at the same time.
 *
 * Serves the folder on localhost, answers the headphone check from the plan, and answers every probe. Without
 * answers.json: the right key 300 ms after the probe starts, except that every 7th probe is answered wrongly and every
 * 25th is left unanswered. With answers.json (online/sft_calib_robot.py): the lab's simulated participant, each key at
 * its own time, so the converted file can be fitted and compared with the curve that produced it.
 * Needs the Playwright that ships with the dev container; not part of the experiment. */
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const fs = require("fs"), path = require("path");
const argv = process.argv.slice(2).filter(a => !a.startsWith("--dir="));
const dirArg = process.argv.find(a => a.startsWith("--dir="));
const out = argv[0] || "sft_calib_browser_test.csv";
const extra = argv[1] ? "?" + argv[1] : "";
const answers = argv[2] ? JSON.parse(fs.readFileSync(argv[2], "utf8")) : null;
const dir = path.join(__dirname, dirArg ? dirArg.slice(6) : "sft_calib");
const freePort = () => new Promise((ok, no) => { const s = require("net").createServer(); s.on("error", no); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => ok(p)); }); });

(async () => {
  const PORT = await freePort();
  const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1"], { cwd: dir, stdio: "ignore" });
  await new Promise(r => setTimeout(r, 1200));
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", e => { errors.push(e.message); console.log("PAGE ERROR:", e.message); });
  await page.route("**/lib.pavlovia.org/**", r => r.abort());                // no Pavlovia here: the page falls back to local mode
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${PORT}/index.html${extra}`);

  let last = -1, lastProbe = "", probes = 0;
  for (;;) {
    if (await page.$("#jspsych-data")) break;
    const st = await page.evaluate(() => {
      const j = window.jsPsychInstance; if (!j) return null;
      const cur = j.getCurrentTrial(); if (!cur) return null;
      return { i: j.getProgress().current_trial_global, choices: Array.isArray(cur.choices) ? cur.choices : null, data: cur.data || {}, probe: window.__probe || null };
    }).catch(() => null);
    if (st && st.probe) {
      const id = `${st.probe.phase}_${st.probe.dim}_${st.probe.row}`;
      if (id !== lastProbe) {
        lastProbe = id; probes++;
        const seen = Date.now();
        if (answers && answers[id]) {                 // part 3 (the double-factorial sets) has no entry: it gets the default answers below
          const a = answers[id];
          if (a.rt_ms < 2950) { await page.waitForTimeout(Math.max(0, a.rt_ms - (Date.now() - seen))); await page.keyboard.press(a.key); }
        } else if (probes % 25 !== 0) {
          const right = st.probe.answer_same === 1 ? "y" : "n", wrong = right === "y" ? "n" : "y";
          await page.waitForTimeout(300); await page.keyboard.press(probes % 7 === 0 ? wrong : right);
        }
        if (probes % 40 === 0) console.log(`  ${probes} probes, ${((Date.now() - t0) / 60000).toFixed(1)} min`);
      }
    } else if (st && st.choices && st.i !== last) {
      last = st.i;
      if (st.choices.includes(" ")) await page.keyboard.press("Space");
      else if (st.data && st.data.task === "screen") await page.keyboard.press("y");     // the two requirement questions
      else if (st.choices.includes("1")) await page.keyboard.press(String(st.data.answer));
    }
    await page.waitForTimeout(25);
  }
  const csv = await page.textContent("#jspsych-data");
  fs.writeFileSync(out, csv);
  const pid = await page.evaluate(() => window.__pid);
  console.log(`done: ${probes} probes, ${((Date.now() - t0) / 60000).toFixed(1)} min, page id ${pid}, ${csv.length} bytes -> ${out}; page errors: ${errors.length}`);
  await browser.close(); server.kill();
  if (errors.length) process.exit(1);
})().catch(e => { console.error(e); process.exit(1); });
