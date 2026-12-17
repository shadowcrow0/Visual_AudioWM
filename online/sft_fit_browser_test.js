/* Runs online/sft_fit_wasm/ in headless Chromium: the page loads sft_fit.js, fetches sft_fit.wasm and fits the trials
 * given on stdin; the result is printed as one JSON line (with the time the fit took in the browser).
 *
 *   echo '{"xs":[...],"rts":[...],"corrects":[...],"dim":"colour","levels":[8,14,20,28,45,70],"seed":42}' | node online/sft_fit_browser_test.js
 *
 * The same input given to run_node.js must give the same numbers to the last bit: a WebAssembly module computes the
 * same thing in every engine. tests/test_sft_fit_wasm.py checks that. Needs the Playwright of the dev container. */
const { chromium } = require("playwright");
const http = require("http"), fs = require("fs"), path = require("path");
const dir = path.join(__dirname, "sft_fit_wasm");
(async () => {
  const args = JSON.parse(fs.readFileSync(0, "utf8"));
  const server = http.createServer((req, res) => {
    const rel = req.url.split("?")[0].replace(/^\/+/, "");
    if (rel === "") { res.writeHead(200, { "Content-Type": "text/html" }); res.end("<!doctype html><meta charset=utf-8><script src='sft_fit.js'></script>"); return; }
    const file = path.join(dir, rel);
    if (!file.startsWith(dir + path.sep) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "Content-Type": rel.endsWith(".wasm") ? "application/wasm" : "text/javascript" });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  const browser = await chromium.launch(), page = await browser.newPage();
  page.on("pageerror", e => { console.error("PAGE ERROR:", e.message); process.exitCode = 1; });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const out = await page.evaluate(async a => {
    const t0 = performance.now();
    const fit = await SftFit.load("sft_fit.wasm");
    const loaded = performance.now() - t0;
    const res = fit.fitPoints(a);
    res.extra.load_ms = loaded; res.extra.user_agent = navigator.userAgent;
    return JSON.stringify(res, (k, v) => (typeof v === "number" && !Number.isFinite(v)) ? String(v) : v);
  }, args);
  process.stdout.write(out);
  await browser.close(); server.close();
})().catch(e => { console.error(e); process.exit(1); });
