/* Run the WebAssembly fit from the command line (the comparison with PyMC and the tests use this):
 *   echo '{"calls":[{"fn":"fitPoints","args":{...}}, {"fn":"logp","args":[x, rt, correct, theta]}]}' | node run_node.js
 * fn: fitPoints (args: an object), fitRaw (args: {x, rt, correct, opt}), logp (args: [x, rt, correct, theta]),
 * pointsFromSummary (args: [summary, dim, levels, nUsed]; "NaN" for a missing number).
 * Prints one JSON line: the list of results, in order (non-finite numbers as strings). */
const fs = require("fs"), path = require("path");
const SftFit = require("./sft_fit.js");
const unstring = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v === "NaN" ? NaN : v]));   // JSON has no NaN: the caller writes "NaN"
(async () => {
  const job = JSON.parse(fs.readFileSync(0, "utf8"));
  const fit = await SftFit.load(fs.readFileSync(path.join(__dirname, "sft_fit.wasm")));
  const out = job.calls.map(c => c.fn === "logp" ? fit.logp(...c.args)
    : c.fn === "pointsFromSummary" ? SftFit.pointsFromSummary(...c.args.map(a => (a && typeof a === "object" && !Array.isArray(a)) ? unstring(a) : a))
    : c.fn === "fitRaw" ? fit.fitRaw(c.args.x, c.args.rt, c.args.correct, c.args.opt) : fit.fitPoints(c.args));
  process.stdout.write(JSON.stringify(out, (k, v) => (typeof v === "number" && !Number.isFinite(v)) ? String(v) : v));
})().catch(e => { console.error(e); process.exit(1); });
