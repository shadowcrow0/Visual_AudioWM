/* Online SFT experiment WITH A RETRO-CUE before every probe of part 3 (jsPsych 7.3.4; 2026-12-31). Project
 * online/sft_retrocue/, design "sft_retrocue"; the lab program is SFT_WM_retrocue_EN.py.
 * THIS FILE IS THIS PROJECT'S OWN SOURCE. It started as a copy of online/sft_calib/experiment.js (the program of
 * online/sft_calib/ and online/sft_main/, which have no cue and are not changed); a fix that both programs need is made
 * in both, by hand. index.html and js/ here ARE copies (online/make_sft_retrocue_stimuli.py takes them from sft_calib/).
 * The plan and every sound are made beforehand by that generator; the browser shows colours, plays files and records keys.
 *
 * What the retro-cue changes, in part 3 only (search for "retro-cue"); parts 1 and 2 are the calibration of sft_main:
 *   A set has two PAIRS: pair 1 = colour 1 + sound 1, pair 2 = colour 2 + sound 2. In every set one pair's colour is a
 *   square and the other's a circle, and one pair's sound is in steady noise and the other's in pulsing noise (the
 *   plan says which: shape1 / shape2 / kind1 / kind2; the sound files are mixed that way).
 *   Every probe: + 0.3 s -> CUE INTERVAL (plan: timing_ms.cue) -> probe -> y / n as before, RT from the probe's onset.
 *       valid    a grey shape on the centre + noise alone: the shape and the noise kind of the PROBED pair
 *       invalid  the shape and the noise kind of the OTHER pair
 *       none     the fixation cross stays, no sound
 *   Which probe gets which cue is the plan's (dealt 2 : 1 : 1 per condition name by the generator). The probe's own
 *   form is the plan's too (retrocue.probe_form: "as_studied" = the probed pair's shape and noise kind, "neutral" = a
 *   diamond and steady noise). The wording the participant reads about the cue is in RETRO_TEXT below.
 *   New columns of a part-3 row: procedure, cue_type, cue_pair, cue_shape, cue_kind, cue_dur (s, the plan's),
 *   snd_seed_cue, cue_file, probed_pair, shape1, shape2, kind1, kind2, probe_form, probe_shape, probe_kind, and what
 *   the page itself saw of the cue interval: cue_drawn (the shape that was on the screen, "fixation" for the cross),
 *   cue_ms (how long the interval lasted on this computer).
 *
 * Since plan version 5 (researcher, 2026-12-17, DECISIONS 42) the page ALSO FITS THE CALIBRATION MODEL, as the lab
 * does on the spot: after each calibration block the lab's fit (js/sft_fit.js + the WebAssembly module in
 * js/sft_fit_wasm.js; source online/sft_fit_wasm/) gives this participant's L (50 % point) and H (plateau), recorded
 * and part 3 is built from them. The plan carries, for every set, a table of foil colours and a file for every foil
 * consonant, so that any pair of levels a fit can return has its stimuli ready (see the generator). If a fit cannot be
 * run (too few usable trials, or the module fails), that dimension falls back to the lab's provisional levels and the
 * data say so (levels_source). online/fit_sft_calib.py still fits offline with PyMC, as a check.
 *
 * One trial, as in the lab (SFT_WM_nochange_EN.py:124 study, :139 probe_trial):
 *   + 0.3 s -> left colour 1 s -> right colour 1 s -> sound 1 (1 s) -> sound 2 (1 s)
 *   + 0.3 s -> ONE colour in the middle together with ONE sound, 1 s; y / n counted from the probe's onset, up to 3 s.
 *   The probe stays its full second even when the key comes earlier (the lab does the same), then the trial ends.
 * Warm-up trials are followed by 0.8 s of "Correct" / "Wrong" / "No response"; calibration trials are not.
 *
 * URL parameters (testing):  ?skipcheck=1   no headphone test        ?maxtrials=N   only N warm-up and N calibration trials per dimension
 *                            ?maxsets=N     only N sets of part 3 (0 = none); part 3 is the double-factorial task, see below
 *                            ?order_seed=N  fixes the order of the calibration trials (default: random, logged)
 *                            ?levels=deH,deL,dpH,dpL   part 3 at these levels whatever the fits say (the fits still run and are recorded)
 *                            ?speed=K       fixation, study items and feedback K times shorter (the cue interval and the probe keep their length)
 * The link carries no participant code: the page makes an id from the date and time, and the researcher gives the
 * code when the file is converted (online/pavlovia_to_sft_retrocue_csv.py --id CODE).
 *
 * Since plan version 6 (researcher, 2026-12-17, DECISIONS 43), as the online GRT page already did:
 *   FULL SCREEN AND ZOOM  the session runs in full screen at 100 % zoom. After the welcome page a button switches to
 *       full screen; whenever full screen is left or a zoom is seen, a cover comes up, no key reaches the task, and the
 *       trial that was running is marked `void` (it is not given to the calibration fit). See "full screen and zoom".
 *   EVERY TRIAL IS SENT   after every answered probe (and after each fit) the rows so far are sent to Pavlovia under
 *       ONE file name (..._trials.csv, replaced each time); the complete file is still sent at the end. See "sent at once".
 *   PROLIFIC              a link that carries Prolific's three parameters
 *           ?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}}
 *       has them recorded (prolific_pid, prolific_study_id, prolific_session_id), and when the session is finished and
 *       saved the participant is sent back to Prolific with the completion code of the plan (cond.prolific). Without
 *       these parameters nothing changes. See "Prolific".
 *
 * Three yes/no questions come first (first language English, wired headphones, night-light filter off); "no" ends the session.
 * Data, one row per probe (task = "sft_calib"): participant, design, plan_seed, order_seed, snr_db, phase (warmup | calib),
 * dim (colour | audio), trial (position in its phase), row (row of the plan: fixes the files and noise seeds), is_match,
 * x_planned, x, other, answer_same, which, c1, c2, probe_col, snd_s1, snd_s2, probe_snd, seed_s1, seed_s2, seed_probe
 * (STRINGS: a 64-bit integer stored as a JS number is rounded), key, rt (ms from probe onset), correct;
 * since version 6 also void ("" | "fullscreen" | "zoom"), fs_exits, zoom_events, zoom_seen, fullscreen, device_pixel_ratio,
 * viewport_w / _h, save_ok, save_fail, save_last_ms, save_last_rows, save_last_error.
 * Part 3, one row per probe (task = "sft_dfp"), the lab's main-task columns: block (0 = practice), set, probe (position in
 * the set), plan_probe, condition, cond_name (the lab's label: AA, HA, LA, AH, AL, HH, LH, HL, LL), col_level and snd_level
 * (A / H / L: what the probe's colour and sound actually are; the lab's label does not use one letter order throughout),
 * targetCol, targetAud, answer_same, the set's twelve stimuli (color1_target ... audio2_L_file), snd_seed_s1 / _s2 / _probe,
 * key, rt, correct; since version 5 also the levels asked for (dfp_de_h, dfp_de_l, dfp_dp_h, dfp_dp_l, levels_source), the
 * difference actually shown on this probe (col_de, snd_dprime; 0 for a studied item) and probe_file.
 * The fits, one row per dimension (task = "sft_fit"): dim, high, low, in_range, n_used, false_alarm, source, fit_ms,
 * warnings and extra (JSON strings: the lab's fields plus rhat_max, divergences).
 * Rounds follow each other without a page in between, as in the lab. */

const params = new URLSearchParams(window.location.search);
const SKIP_CHECK = params.get("skipcheck") === "1";
const MAX_TRIALS = params.get("maxtrials") ? parseInt(params.get("maxtrials")) : null;
const MAX_SETS = params.get("maxsets") !== null && params.get("maxsets") !== "" ? parseInt(params.get("maxsets")) : null;   // testing: sets of part 3 (0 = no part 3)
const SPEED = params.get("speed") ? Math.max(1, parseFloat(params.get("speed"))) : 1;   // testing: fixation, study items and feedback K times shorter (the probe and its answer window keep their length)
const FORCED_LEVELS = params.get("levels") ? params.get("levels").split(",").map(Number) : null;                         // testing: dE H, dE L, d' H, d' L for part 3
const ORDER_SEED = params.get("order_seed") ? (parseInt(params.get("order_seed")) >>> 0) : (Math.floor(Math.random() * 4294967296) >>> 0);
const HP_PASS = 5;
// ---- retro-cue ----
// The page's squares are 100 px boxes (index.html, .patch). A circle is the same box with round corners (diameter = the
// square's side), a diamond the same box turned 45 degrees: set as inline styles, so that index.html stays the copy of
// online/sft_calib/index.html.
const SHAPE_CSS = { square: "", circle: "border-radius:50%;", diamond: "transform:rotate(45deg);" };
// What the participant reads about the cue on the first page of part 3 (the researcher's to change; the lab's wording is
// MAIN_TEXT in SFT_WM_retrocue_EN.py). `neutral` is added when the plan's probe form is "neutral".
const RETRO_TEXT = {
  study: "One colour is a square and the other a circle. One sound comes in a steady noise and the other in a pulsing noise.",
  cue: "Before most questions a grey shape appears together with a short noise. They usually, but not always, point to the colour that had that shape and the sound that had that kind of noise. Sometimes there is no grey shape and no noise.",
  answer: "Then one colour-and-sound pair follows. Answer about THAT pair:",
  neutral: "In each question the colour is shown as a diamond: only the colour itself matters." };
const onPavlovia = typeof jsPsychPavlovia !== "undefined";
// ---- Prolific (version 6) ----
// Prolific puts three values into the study link; the page records them and, at the very end, sends the participant
// back with the completion code. A participant who did not come from Prolific has none of them and sees no difference.
const PROLIFIC = { pid: params.get("PROLIFIC_PID") || "", study: params.get("STUDY_ID") || "", session: params.get("SESSION_ID") || "" };
const FROM_PROLIFIC = PROLIFIC.pid !== "";
const PROLIFIC_RETURN = "<p class='center'>To end your participation, please go back to Prolific and <b>return your submission</b> (\"Stop without completing\").</p>";
// Pavlovia's plugin asks "leave this page?" on every unload and never takes that question back (its _finish removes a
// listener it did not keep). Once the data are saved and the page itself sends the participant on, the question is
// wrong: this listener is registered first and silences the others from then on.
let leaving = false;
window.addEventListener("beforeunload", e => { if (leaving) e.stopImmediatePropagation(); }, true);

function fatal(what) {
  document.body.innerHTML = `<div class="fatal"><p><b>The test could not start.</b></p><p>${what}</p>
    <p>Nothing has been recorded. Please send this message to the researcher.</p></div>`;
  throw new Error("sft online: " + what.replace(/<[^>]+>/g, ""));
}
const LIBS = [["js/jspsych.js", typeof initJsPsych], ["js/plugin-html-keyboard-response.js", typeof jsPsychHtmlKeyboardResponse],
              ["js/plugin-audio-keyboard-response.js", typeof jsPsychAudioKeyboardResponse], ["js/plugin-preload.js", typeof jsPsychPreload]];
// the two files of the calibration fit are not on any CDN: if one is missing the page says so
const BROKEN = (LIBS[0][1] === "undefined" ? [LIBS[0][0]] : LIBS.filter(([, t]) => t === "undefined").map(([f]) => f))
  .concat(typeof SftFit === "undefined" ? ["js/sft_fit.js"] : []).concat(typeof SFT_FIT_WASM === "undefined" ? ["js/sft_fit_wasm.js"] : []);
if (BROKEN.length) fatal(`These program files are missing or incomplete on the server: <code>${BROKEN.join("</code>, <code>")}</code>.`);

function loadJson(name) {
  return fetch(name).then(r => { if (!r.ok) throw new Error(`<code>${name}</code> (the server answered ${r.status})`); return r.text(); })
    .then(txt => { try { return JSON.parse(txt); } catch (e) { throw new Error(`<code>${name}</code> (incomplete: ${txt.length} characters arrived)`); } },
          e => { throw (String(e.message).startsWith("<code>") ? e : new Error(`<code>${name}</code> (${e.message})`)); });
}

// Seeded shuffle (mulberry32 + Fisher-Yates) so the order can be rebuilt from order_seed.
function shuffled(n, seed) {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx;
}

function participantId() {
  const d = new Date(), z = n => String(n).padStart(2, "0");
  return `P${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`;
}

// ---- the probe: one colour + one sound, y / n from its onset ----
// jsPsych's own audio plugin either ends the trial at the key (cutting the probe short) or waits out the whole window.
// The lab does neither: the probe always stays 1 s, and the trial ends at the key if it came later than that, or at 3 s.
class SftProbePlugin {
  constructor(jsPsych) { this.jsPsych = jsPsych; }
  trial(display, trial) {
    display.innerHTML = `<div class="stage"><div class="patch centre" id="probe-patch" data-shape="${trial.shape}" style="background:${trial.color};${SHAPE_CSS[trial.shape] || ""}"></div></div>`;
    const api = this.jsPsych.pluginAPI;
    const audio = new Audio(trial.audio);
    let resp = null, done = false;
    const end = () => {
      if (done) return;
      done = true;
      audio.pause(); api.cancelAllKeyboardResponses(); api.clearAllTimeouts(); display.innerHTML = "";
      this.jsPsych.finishTrial({ response: resp ? resp.key : null, rt: resp ? Math.round(resp.rt) : null });
    };
    audio.play().catch(() => {});                                   // a blocked play() must not hang the trial; the missing sound shows in the data as a guess
    api.getKeyboardResponse({ valid_responses: ["y", "n"], rt_method: "performance", persist: false, allow_held_key: false,
      callback_function: info => { resp = info; api.setTimeout(end, Math.max(0, trial.probe_ms - info.rt)); } });
    api.setTimeout(() => { const p = document.getElementById("probe-patch"); if (p) p.style.visibility = "hidden"; }, trial.probe_ms);
    api.setTimeout(end, trial.window_ms);
  }
}
SftProbePlugin.info = { name: "sft-probe", parameters: {
  color: { type: jsPsychModule.ParameterType.STRING, default: undefined }, audio: { type: jsPsychModule.ParameterType.AUDIO, default: undefined },
  shape: { type: jsPsychModule.ParameterType.STRING, default: "square" },     // retro-cue: how the probe's colour is drawn (the calibration gives nothing: a square)
  probe_ms: { type: jsPsychModule.ParameterType.INT, default: 1000 }, window_ms: { type: jsPsychModule.ParameterType.INT, default: 3000 } } };

// A trial that ends when a promise does: the page uses it to hold the next trial back while the full-screen cover is up.
class SftWaitPlugin {
  constructor(jsPsych) { this.jsPsych = jsPsych; }
  trial(display, trial) { display.innerHTML = trial.html; Promise.resolve(trial.until()).then(() => this.jsPsych.finishTrial({})); }
}
SftWaitPlugin.info = { name: "sft-wait", parameters: {
  until: { type: jsPsychModule.ParameterType.FUNCTION, default: undefined }, html: { type: jsPsychModule.ParameterType.HTML_STRING, default: "" } } };

const PID = participantId();
window.__pid = PID;                      // test hook
const hooks = { row: null, end: null, done: null };   // filled in once the plan has arrived (the saver, the full-screen guard, the return to Prolific)
let DESIGN = "sft_retrocue";             // the plan's design name, known once conditions.json has arrived
const jsPsych = initJsPsych({
  on_data_update: d => { if (hooks.row) hooks.row(d); },
  on_finish: () => {
    if (hooks.end) hooks.end();            // the full-screen guard stands down before full screen is left
    if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
    if (!onPavlovia) {
      const csv = jsPsych.data.get().csv();
      const pre = document.createElement("pre"); pre.id = "jspsych-data"; pre.textContent = csv; document.body.appendChild(pre);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `${PID}_${DESIGN}.csv`;
      a.textContent = "Download the data file"; a.style.cssText = "display:block;color:#9cf;font-size:24px;margin:40px";
      document.body.appendChild(a);
    }
    if (hooks.done) hooks.done();          // back to Prolific, if the session came from there and ran to its end
  }
});
window.jsPsychInstance = jsPsych;        // test hook

const SRC = {};
const b64url = (b64) => { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return URL.createObjectURL(new Blob([u], { type: "audio/wav" })); };
const snd = (name) => SRC[name.replace(/^stim\//, "")] || name;
const say = html => { document.body.innerHTML = `<p style='font-size:22px;margin:40px'>${html}</p>`; };
say("Loading…");

// The plan names the bundles of part 3 if it has one (their number depends on the plan); the calibration always has six parts.
const b64bytes = b64 => { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
let FIT = null, fitLoadError = "";
loadJson("conditions.json").then(cond => {
  DESIGN = cond.design;
  const parts = (SKIP_CHECK ? [] : ["hp"]).concat(["p1", "p2", "p3", "p4", "p5", "p6"]).concat(cond.dfp && MAX_SETS !== 0 ? Object.keys(cond.dfp.bundle_groups) : []);
  let arrived = 0;
  const tick = () => say(`Loading the sounds: ${arrived} of ${parts.length} files (about ${cond.dfp ? 50 : 25} MB). This can take a few minutes; please wait…`);
  tick();
  // the calibration fit: instantiated now, so that a browser that cannot run it is known before the session starts
  const fit = (SFT_FIT_WASM.sha256 !== cond.fit.wasm_sha256 ? Promise.reject(new Error("js/sft_fit_wasm.js is not the module the plan names"))
               : SftFit.load(b64bytes(SFT_FIT_WASM.b64))).then(f => { FIT = f; }, e => { fitLoadError = String(e && e.message).slice(0, 160); });
  return Promise.all([fit].concat(parts.map(g => loadJson(`bundles/stim_${g}.json`).then(b => { arrived++; tick(); return b; })))).then(([, ...bundles]) => [cond, ...bundles]);
})
.catch(e => fatal(`This file could not be loaded: ${e.message}.`))
.then(([cond, ...bundles]) => {
  bundles.forEach(b => Object.entries(b).forEach(([name, b64]) => { SRC[name] = b64url(b64); }));
  const T = Object.assign({}, cond.timing_ms);
  ["fix", "colour", "sound", "feedback"].forEach(k => { T[k] = T[k] / SPEED; });     // T.cue, T.probe and T.window keep their length
  // which trials of the plan this session runs: all of them, or the first N of each phase when testing
  const pick = (dim, phase) => { const rows = cond.trials.filter(t => t.dim === dim && t.phase === phase); return MAX_TRIALS === null ? rows : rows.slice(0, MAX_TRIALS); };
  const blocks = ["colour", "audio"].map((dim, k) => {
    const warm = pick(dim, "warmup"), cal = pick(dim, "calib");
    // the warm-up keeps the plan's order (match, easiest, match, ...); the calibration trials are shuffled per participant
    return { dim, warm, cal: shuffled(cal.length, (ORDER_SEED + k) >>> 0).map(i => cal[i]) };
  });
  const used = blocks.flatMap(b => b.warm.concat(b.cal));
  // part 3, the double-factorial task (the plan of this project always has one): the practice set(s), then the
  // sets without feedback (all of them unless ?maxsets=N)
  const D = cond.dfp || null;
  const dfpSets = !D ? [] : D.sets.filter(st => st.block === 0).slice(0, MAX_SETS === null ? D.n_practice_sets : Math.min(MAX_SETS, D.n_practice_sets))
    .concat(D.sets.filter(st => st.block === 1).slice(0, MAX_SETS === null ? D.n_sets : MAX_SETS));
  const N_PARTS = D ? 3 : 2;             // what the instruction pages count: two calibrations, and the main task if there is one
  const want = used.flatMap(t => [t.file_s1, t.file_s2, t.file_probe]).concat(dfpSets.flatMap(st => [st.file_s1, st.file_s2].concat(st.probes.flatMap(q => (q.file ? [q.file] : Object.values(q.files)).concat(q.cue_file ? [q.cue_file] : [])))))
    .concat(SKIP_CHECK ? [] : cond.headphone_check.flatMap(t => t.files));
  const lost = want.filter(f => !SRC[f.replace(/^stim\//, "")]);
  if (lost.length) fatal(`${lost.length} of the ${want.length} sounds are not in the uploaded <code>bundles/</code> files (first one: <code>${lost[0]}</code>).`);
  document.body.innerHTML = "";
  window.__hp = cond.headphone_check;    // test hook
  jsPsych.data.addProperties({ native_english: "", wired_headphones: "", night_light_off: "" });
  jsPsych.data.addProperties({ participant: PID, id_source: "generated", design: cond.design, version: cond.version, plan_seed: cond.plan_seed, order_seed: String(ORDER_SEED),
                               snr_db: cond.snr_db, test_maxtrials: MAX_TRIALS === null ? "" : MAX_TRIALS, test_maxsets: MAX_SETS === null ? "" : MAX_SETS,
                               test_levels: FORCED_LEVELS ? FORCED_LEVELS.join("/") : "", test_speed: SPEED === 1 ? "" : SPEED, user_agent: navigator.userAgent,
                               prolific_pid: PROLIFIC.pid, prolific_study_id: PROLIFIC.study, prolific_session_id: PROLIFIC.session });
  // ---- what the page can see of things that change colours (recorded, nobody is turned away; DECISIONS 42) ----
  // A night-light filter (Night Shift, Night light, f.lux) is applied by the system after the page is drawn: no page can
  // see it. What can be seen: the local hour (such filters usually come on at sunset), a forced-colours / high-contrast
  // mode, inverted colours, the colour gamut the browser reports, and whether a style the page sets comes back changed
  // (extensions that recolour pages, e.g. dark-mode extensions, rewrite styles).
  const mq = q => (window.matchMedia ? (window.matchMedia(q).matches ? 1 : 0) : "");
  const probeStyle = (() => { const d = document.createElement("div"); d.style.cssText = "position:absolute;left:-99px;width:9px;height:9px;background:#7f4b9c";
                              document.body.appendChild(d); const v = getComputedStyle(d).backgroundColor.replace(/\s+/g, ""); d.remove(); return v; })();
  const now = new Date();
  jsPsych.data.addProperties({ local_hour: now.getHours() + now.getMinutes() / 60, tz_offset_min: now.getTimezoneOffset(),
                               forced_colors: mq("(forced-colors: active)"), inverted_colors: mq("(inverted-colors: inverted)"), prefers_dark: mq("(prefers-color-scheme: dark)"),
                               color_gamut: mq("(color-gamut: rec2020)") ? "rec2020" : mq("(color-gamut: p3)") ? "p3" : mq("(color-gamut: srgb)") ? "srgb" : "",
                               style_probe: probeStyle, style_changed: probeStyle === "rgb(127,75,156)" ? 0 : 1 });

  // ---- full screen and zoom (version 6; researcher, 2026-12-17: as the online GRT page, online/grt_calib/experiment.js) ----
  // What a page can and cannot do about the two:
  //  * Full screen can only be entered on a click or a key press, and the participant can always leave it (Esc). So
  //    the page asks for it on a button, and whenever it is lost a cover with that button comes up.
  //  * Zoom cannot be switched off. The page swallows the shortcuts it is allowed to (Ctrl / Cmd with + and -, Ctrl with
  //    the wheel, a pinch on a trackpad), and it LOOKS: a pinch zoom must be 1; the viewport's size and
  //    devicePixelRatio must stay what they were when full screen was entered; and where the browser shows its zoom
  //    (Chrome, Edge, Safari: the window's outer size over its inner size) that must be 100 %. Firefox does not show
  //    it: there only a CHANGE after the start is seen, and the participant is asked to press Ctrl+0 first.
  // While the cover is up no key reaches the task. The trial during which it came up runs on underneath (its timing is
  // jsPsych's) and is marked void: it is recorded, and the calibration fit does not use it. The next trial does not
  // start before the cover is gone (SftWaitPlugin at the head of every trial and of every probe of part 3).
  const DISP = cond.display;
  const TXT = {
    fs_gate: "<p>This test runs in full screen, with the browser's zoom at 100 %.</p><p>1. Press Ctrl and 0 together (on a Mac: Command and 0). That sets the zoom to 100 %.<br>2. Click the button below to switch to full screen.</p>"
           + "<p>Please stay in full screen until the test says it is finished: do not press Esc, do not zoom, and do not switch to another window.</p>",
    fs_button: "Go to full screen",
    fs_lost: "<p>The test is no longer in full screen.</p><p>Click the button to go back to full screen. The test continues from there.</p>",
    zoom_lost: "<p>The page is zoomed.</p><p>Press Ctrl and 0 together (on a Mac: Command and 0) to set the zoom back to 100 %. The test continues as soon as the zoom is back.</p>",
    fs_unsupported: "This browser cannot show a page in full screen, which this test needs. Please use a current version of Chrome, Edge or Firefox on a computer.",
    fb_void: "Interrupted: this trial does not count", saving: "Saving the data. Please do not close this window." };
  const guard = { armed: false, active: false, shown: "", base: null, fs_exits: 0, zoom_events: 0, onTrip: null, el: null, timer: null };
  const inFs = () => !!(document.fullscreenElement || document.webkitFullscreenElement);
  const askFs = () => { const r = document.documentElement, f = r.requestFullscreen || r.webkitRequestFullscreen; return f ? Promise.resolve(f.call(r)).catch(() => {}) : Promise.resolve(); };
  function zoomSeen() {                    // the zoom as far as the browser shows it; 1 = 100 %
    const rw = window.outerWidth && window.innerWidth ? window.outerWidth / window.innerWidth : 1;
    const rh = window.outerHeight && window.innerHeight ? window.outerHeight / window.innerHeight : 1;
    // zoom changes both directions alike; a side panel or the browser's own bars change only one of them
    return Math.min(rw, rh) > 1 ? Math.min(rw, rh) : Math.max(rw, rh) < 1 ? Math.max(rw, rh) : 1;
  }
  function zoomBad() {                     // "" = fine; otherwise what was seen
    const tol = DISP.zoom_tolerance, vv = window.visualViewport ? window.visualViewport.scale : 1, b = guard.base;
    if (Math.abs(vv - 1) > tol) return "pinch";
    if (Math.abs(zoomSeen() - 1) > tol) return "zoom";
    if (b && window.devicePixelRatio !== b.dpr) return "ratio";
    if (b && inFs() && (Math.abs(window.innerWidth - b.w) > 1 || Math.abs(window.innerHeight - b.h) > 1)) return "size";
    return "";
  }
  function showCover(why) {
    guard.shown = why;
    if (!guard.el) { guard.el = document.createElement("div"); guard.el.id = "guard"; }
    if (!guard.el.isConnected) document.body.appendChild(guard.el);
    if (!why) { guard.el.style.display = "none"; guard.el.innerHTML = ""; return; }
    guard.el.innerHTML = `<div class='covertext'>${why === "fullscreen" ? TXT.fs_lost : TXT.zoom_lost}</div>`
      + (why === "fullscreen" ? `<p><button id='fs-back' class='fsbtn'>${TXT.fs_button}</button></p>` : "");
    guard.el.style.display = "flex";
    const b = document.getElementById("fs-back");
    if (b) b.addEventListener("click", () => askFs().then(() => setTimeout(guardCheck, 200)));
  }
  function guardCheck() {
    if (!guard.armed) return;
    const z = zoomBad();
    const why = (DISP.require_fullscreen && !inFs()) ? "fullscreen" : z ? "zoom" : "";
    if (why && !guard.active) {            // it has just been lost
      guard.active = true;
      if (why === "fullscreen") guard.fs_exits++; else guard.zoom_events++;
      if (guard.onTrip) guard.onTrip(why);
    }
    if (why !== guard.shown) showCover(why);
    if (!why) guard.active = false;
    window.__guard = { active: guard.active, why, seen: z, fs_exits: guard.fs_exits, zoom_events: guard.zoom_events };   // test hook
  }
  guard.whenClear = () => new Promise(res => { const f = () => (guard.active ? setTimeout(f, 100) : res()); f(); });
  function armGuard() {
    guard.base = { dpr: window.devicePixelRatio, w: window.innerWidth, h: window.innerHeight };
    guard.armed = true;
    ["fullscreenchange", "webkitfullscreenchange"].forEach(n => document.addEventListener(n, guardCheck));
    window.addEventListener("resize", guardCheck);
    if (window.visualViewport) window.visualViewport.addEventListener("resize", guardCheck);
    guard.timer = setInterval(guardCheck, DISP.poll_ms);
    guardCheck();
  }
  hooks.end = () => { guard.armed = false; guard.active = false; clearInterval(guard.timer); if (guard.el) guard.el.style.display = "none"; };
  // the zoom shortcuts a page may swallow; Ctrl/Cmd+0 (back to 100 %) is left alone. Under the cover no key reaches the task.
  window.addEventListener("keydown", e => {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && ["+", "-", "=", "_"].includes(e.key)) e.preventDefault();
    if (guard.active) e.stopImmediatePropagation();
  }, true);
  window.addEventListener("keyup", e => { if (guard.active) e.stopImmediatePropagation(); }, true);
  window.addEventListener("wheel", e => { if (e.ctrlKey) e.preventDefault(); }, { passive: false, capture: true });
  ["gesturestart", "gesturechange"].forEach(n => window.addEventListener(n, e => e.preventDefault()));
  // Which trial an interruption belongs to: `scope` is the trial (or, in part 3, the study or the probe) now running.
  let scope = null;
  guard.onTrip = why => { if (scope && !scope.void) scope.void = why; };
  const hold = (then) => ({ type: SftWaitPlugin, until: () => guard.whenClear(), html: "", on_finish: () => { then(); } });   // never start under the cover

  // ---- every answered probe is sent to Pavlovia at once (version 6; as online/grt_calib/experiment.js) ----
  // Until version 5 the data left the browser once, at the end: a participant who closed the page, or whose last
  // upload failed, left nothing. Now, after every probe of the task (and after each fit), the rows recorded so far are
  // sent, always under the SAME file name (<experiment>_<id>_SESSION_<start>_trials.csv), so that the server keeps one
  // file per session, each upload replacing the one before. Only rows that have a `task` are in it (questions,
  // headphone check, probes, fits): the fixation and study displays in between are rows too and would make every upload
  // six times as large; the complete file at the end has them all. The request is the one Pavlovia's own plugin makes
  // for the final file (jspsych-7-pavlovia-2022.1.1.js, _uploadData: POST .../sessions/<token>/results with key and
  // value), under the plugin's own condition: the experiment is RUNNING and this is not a pilot run. In a pilot run, or
  // without Pavlovia, nothing is sent trial by trial; the complete file is offered for download at the end as before.
  // One upload at a time; a trial that ends while one is on its way marks the data as newer and one more follows.
  // A failed upload is counted and the next trial tries again with everything; it never stops the session.
  const stamp = (() => { const d = new Date(), z = n => ("0" + n).slice(-2); return `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())}_${z(d.getHours())}h${z(d.getMinutes())}.${z(d.getSeconds())}.${d.getMilliseconds()}`; })();
  const saver = { busy: false, dirty: false, ok: 0, fail: 0, last_ms: null, last_rows: 0, last_error: "", current: Promise.resolve(false), key: null };
  function saverReady() {
    if (!cond.save.every_trial || !onPavlovia) return false;
    const c = jsPsychPavlovia._config || {}, m = jsPsychPavlovia._serverMsg;
    return !!(c.session && c.session.status === "OPEN" && c.experiment && c.experiment.status === "RUNNING" && !(m && m.has("__pilotToken")));
  }
  function saveNow() {
    if (!saverReady()) return Promise.resolve(false);
    if (saver.busy) { saver.dirty = true; return saver.current; }
    saver.busy = true; saver.dirty = false;
    const c = jsPsychPavlovia._config, t0 = performance.now();
    if (!saver.key) saver.key = `${c.experiment.name}_${PID}_SESSION_${stamp}_trials.csv`;
    const part = jsPsych.data.get().filterCustom(r => !!r.task), rows = part.count();
    const form = new FormData(); form.append("key", saver.key); form.append("value", part.csv());
    const url = c.pavlovia.URL + "/api/v2/experiments/" + c.gitlab.projectId + "/sessions/" + c.session.token + "/results";
    saver.current = fetch(url, { method: "POST", mode: "cors", cache: "no-cache", credentials: "same-origin", redirect: "follow", referrerPolicy: "no-referrer", body: form })
      .then(r => r.json()).then(j => { if (j && j.error) throw new Error(typeof j.error === "string" ? j.error : JSON.stringify(j.error)); saver.ok++; saver.last_rows = rows; saver.last_ms = Math.round(performance.now() - t0); return true; })
      .catch(e => { saver.fail++; saver.last_error = String(e && e.message).slice(0, 120); return false; })
      .then(ok => { saver.busy = false; return saver.dirty ? saveNow() : ok; });
    return saver.current;
  }
  hooks.row = d => { if (d.task === "sft_calib" || d.task === "sft_dfp" || d.task === "sft_fit") saveNow(); };
  window.__saver = saver;                  // test hook
  // what every probe row says about the display and the uploads at the moment it ended
  const stampRow = (d, voided) => Object.assign(d, { void: voided || "", fs_exits: guard.fs_exits, zoom_events: guard.zoom_events, zoom_seen: Math.round(zoomSeen() * 1000) / 1000,
    fullscreen: inFs() ? 1 : 0, device_pixel_ratio: window.devicePixelRatio, viewport_w: window.innerWidth, viewport_h: window.innerHeight,
    save_ok: saver.ok, save_fail: saver.fail, save_last_ms: saver.last_ms, save_last_rows: saver.last_rows, save_last_error: saver.last_error });

  // ---- Prolific (version 6) ----
  // A session that ran to its end and whose data are saved goes back to Prolific with the plan's completion code
  // (cond.prolific.completion_code, set in the generator: every Prolific study has its own). A session that ends early
  // (a requirement answered "no", the headphone check failed) is told to return the submission; it gets no code.
  // If the plan has no code yet, the last page says so and the participant is not sent anywhere.
  const PCODE = (cond.prolific && cond.prolific.completion_code) || "";
  const prolificUrl = "https://app.prolific.com/submissions/complete?cc=" + encodeURIComponent(PCODE);
  let completed = false;
  hooks.done = () => {
    if (!FROM_PROLIFIC || !completed || !PCODE) return;
    window.__prolific = { url: prolificUrl };          // test hook
    setTimeout(() => { leaving = true; window.location.href = prolificUrl; }, onPavlovia ? 0 : 1500);   // local run: the data file is on the page first
  };
  const endEarly = html => jsPsych.endExperiment(html + (FROM_PROLIFIC ? PROLIFIC_RETURN : ""));

  const timeline = [];
  if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "init" });
  timeline.push({ type: jsPsychPreload, audio: want.map(snd), show_progress_bar: true, max_load_time: 600000,
                  message: "<p class='center'>Preparing the sounds…</p>" });

  const page = (html) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: [" "], post_trial_gap: 300 });
  const still = (html, ms) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: "NO_KEYS", trial_duration: ms });
  const stage = (inner) => `<div class="stage">${inner}</div>`;
  const FIX = stage("<div class='fixmark'>+</div>");
  const nTotal = used.length;

  timeline.push(page(`<p>Welcome. This test takes about ${cond.minutes} minutes. It is for people whose <b>first language is English</b>.</p>
    <p><b>Please use wired headphones</b> (not Bluetooth or other wireless ones, which delay the sound), sit somewhere quiet, and use a computer with a keyboard (not a phone or tablet).</p>
    <p>Set the volume to a comfortable level now (it will not change during the test). Please do not change the screen brightness or switch on a night-light mode during the test.</p>
    <p>The test runs in full screen. Press the space bar to continue.</p>`));

  // ---- the full-screen gate (version 6): nothing goes on until the page is in full screen and no zoom is seen ----
  // The lab window is full screen. Here the participant is asked to reset the zoom (Ctrl+0) and to click a button
  // (full screen needs a click). The reference values the guard compares with are read 400 ms after full screen is
  // reached: the viewport takes a moment to grow.
  timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", data: { task: "fsgate" },
    stimulus: `${TXT.fs_gate}<p class='center'><button id='fs-go' class='fsbtn'>${TXT.fs_button}</button></p><p class='center' id='fs-msg' style='min-height:2.4em;color:#ffd27a'></p>`,
    on_load: () => {
      const t0 = performance.now(), root = document.documentElement;
      let clicks = 0, done = false, timer = null;
      if (DISP.require_fullscreen && !(root.requestFullscreen || root.webkitRequestFullscreen)) {
        endEarly(`<p class='center'>${TXT.fs_unsupported}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); return;
      }
      const pass = () => {
        if (done || (DISP.require_fullscreen && !inFs())) return;
        const m = document.getElementById("fs-msg");
        if (zoomBad()) { if (m) m.innerHTML = TXT.zoom_lost.replace(/<\/?p>/g, " "); return; }
        done = true; clearInterval(timer); if (m) m.textContent = "";
        setTimeout(() => {
          armGuard();
          jsPsych.data.addProperties({ fs_gate_ms: Math.round(performance.now() - t0), fs_gate_clicks: clicks, dpr_start: guard.base.dpr, screen_w: window.screen.width, screen_h: window.screen.height });
          window.__fsgate = null;
          jsPsych.finishTrial({ zoom_seen: Math.round(zoomSeen() * 1000) / 1000 });
        }, 400);
      };
      document.getElementById("fs-go").addEventListener("click", () => { clicks++; askFs().then(pass); });
      timer = setInterval(pass, 300);      // also when full screen was reached another way, or once the zoom has been reset
      const r = document.getElementById("fs-go").getBoundingClientRect();
      window.__fsgate = { x: r.left + r.width / 2, y: r.top + r.height / 2 };      // test hook
    } });

  // Two requirements (researcher 2026-12-07), asked and recorded; "no" to either ends the session before any trial.
  // English as a first language: the sounds to be told apart are English consonants. Wired headphones: wireless ones
  // delay the sound by an amount the page cannot measure, and this stage's model uses response times.
  const ask = (name, html, sorry) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: `<p class='center'>${html}</p><p class='center'>Press <b>Y</b> for yes or <b>N</b> for no.</p>`,
    choices: ["y", "n"], data: { task: "screen", question: name }, post_trial_gap: 300,
    on_finish: d => { const yes = String(d.response).toLowerCase() === "y"; jsPsych.data.addProperties({ [name]: yes ? 1 : 0 });
                      if (!yes) endEarly(`<p class='center'>${sorry}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); } });
  timeline.push(ask("native_english", "Is English your first language?", "This study is only for people whose first language is English, so the session ends here."));
  timeline.push(ask("wired_headphones", "Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?", "This study needs wired headphones. Please come back to this page when you have a pair."));
  // Night-light filters (researcher 2026-12-17, DECISIONS 42): they change the colours after the page has drawn them and no
  // page can see them, so the participant is asked to switch them off and to say so. Self-report, like the two above.
  timeline.push(ask("night_light_off", "Colours matter in this study. Please switch OFF any night-light or blue-light filter now, and leave it off until the end (Windows: Night light; Mac: Night Shift and True Tone; also apps such as f.lux). Is every such filter switched off?", "This study needs the screen's normal colours. Please switch the filter off and open this page again."));

  if (!SKIP_CHECK) {                     // headphone screening (Woods et al., 2017), as in the other online studies
    timeline.push(page(`<p>First a short headphone check (${cond.headphone_check.length} trials).</p>
      <p>You will hear three tones. One of them is <b>quieter</b> than the other two. Press <b>1</b>, <b>2</b> or <b>3</b> for the quietest tone.</p>
      <p>Press the space bar to begin.</p>`));
    cond.headphone_check.forEach(t => {
      t.files.forEach((f, i) => timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(f), choices: "NO_KEYS", trial_ends_after_audio: true,
                                                prompt: `<div class='fix'>${i + 1}</div>`, post_trial_gap: 300 }));
      timeline.push({ type: jsPsychHtmlKeyboardResponse, stimulus: "<p class='center'>Which tone was the quietest?  1 / 2 / 3</p>", choices: ["1", "2", "3"],
                      data: { task: "hpcheck", trial: t.trial, answer: t.answer, kinds: t.kinds.join("|") },
                      on_finish: d => { d.correct = (parseInt(d.response) === d.answer) ? 1 : 0; }, post_trial_gap: 400 });
    });
    timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: [" "],
      stimulus: () => {
        const n = jsPsych.data.get().filter({ task: "hpcheck" }).select("correct").sum();
        jsPsych.data.addProperties({ hp_correct: n, hp_pass: n >= HP_PASS ? 1 : 0 });
        return n >= HP_PASS ? "<p class='center'>Headphone check passed. Press the space bar to continue.</p>"
          : `<p class='center'>The headphone check did not pass (${n}/${cond.headphone_check.length}).</p><p class='center'>Please put on headphones, check that both sides work, and reload the page to try again. Press the space bar to end.</p>`;
      },
      on_finish: () => { if (jsPsych.data.get().last(1).values()[0].hp_pass === 0) endEarly("<p class='center'>Thank you.</p>"); } });
  }

  // ---- one trial ----
  const pushTrial = (t, k, feedback) => {
    const base = { task: "sft_calib", phase: t.phase, dim: t.dim, trial: k + 1, row: t.row, is_match: t.is_match, x_planned: t.x_planned, x: t.x,
                   other: t.other, answer_same: t.answer_same, which: t.which, c1: t.c1, c2: t.c2, probe_col: t.probe_col,
                   snd_s1: t.snd_s1, snd_s2: t.snd_s2, probe_snd: t.probe_snd, seed_s1: String(t.seed_s1), seed_s2: String(t.seed_s2), seed_probe: String(t.seed_probe) };
    timeline.push(hold(() => { scope = { void: "" }; }));          // the trial starts here: an interruption from now to the answer makes it void
    timeline.push(still(FIX, T.fix));
    timeline.push(still(stage(`<div class="patch left" style="background:${t.c1}"></div>`), T.colour));
    timeline.push(still(stage(`<div class="patch right" style="background:${t.c2}"></div>`), T.colour));
    [t.file_s1, t.file_s2].forEach(f => timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(f), choices: "NO_KEYS",
                                                        trial_duration: T.sound, prompt: stage("") }));
    timeline.push(still(FIX, T.fix));
    timeline.push({ type: SftProbePlugin, color: t.probe_col, audio: snd(t.file_probe), probe_ms: T.probe, window_ms: T.window, data: base,
                    on_start: () => { window.__probe = { phase: t.phase, dim: t.dim, row: t.row, trial: k + 1, answer_same: t.answer_same, x: t.x, other: t.other }; },   // test hook
                    on_finish: d => { window.__probe = null; d.key = d.response; d.correct = d.response === null ? null : ((d.response === "y") === (d.answer_same === 1) ? 1 : 0);
                                      stampRow(d, scope && scope.void); scope = null; } });
    if (feedback)
      timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: T.feedback,
                      stimulus: () => { const d = jsPsych.data.get().filter({ task: "sft_calib" }).last(1).values()[0];
                                        return stage(`<div class='fixmark small'>${d.void ? TXT.fb_void : d.response === null ? "No response" : d.correct ? "Correct" : "Wrong"}</div>`); } });
  };

  // ---- the calibration fit, right after a dimension's calibration trials (SFT_WM_nochange_EN.py:349-361) ----
  // The trials the lab uses: the other dimension shows the studied item, not a match, answered, RT_MIN <= rt <= RT_MAX.
  // Online also: not void (full screen or zoom was lost during the trial; version 6).
  // The fit is the lab's (adaptive_vawm_EN.fit_points) compiled to WebAssembly; it takes about a second, during which
  // the page shows the lab's "Calculating" line. A dimension whose fit cannot be run keeps the provisional levels.
  const PROV = cond.levels_provisional;
  const LV = { colour: { high: PROV.de_h, low: PROV.de_l, source: "provisional: not fitted" }, audio: { high: PROV.dp_h, low: PROV.dp_l, source: "provisional: not fitted" } };
  const runFit = dim => {
    const rows = jsPsych.data.get().filter({ task: "sft_calib", phase: "calib", dim }).values();
    const use = rows.filter(r => !r.void && r.other === "T" && !r.is_match && r.key !== null && r.rt / 1000 >= cond.rt_min_s && r.rt / 1000 <= cond.rt_max_s);
    const same = rows.filter(r => !r.void && r.other === "T" && r.is_match && r.key !== null);
    const out = { task: "sft_fit", dim, n_void: rows.filter(r => r.void).length, n_used: use.length, false_alarm: same.length ? same.filter(r => r.key === "n").length / same.length : null,
                  high: LV[dim].high, low: LV[dim].low, in_range: null, warnings: "[]", extra: "{}", source: "", fit_ms: null };
    const t0 = performance.now();
    try {
      if (!FIT) throw new Error("the fit module did not load" + (fitLoadError ? ": " + fitLoadError : ""));
      if (use.length < 6 || new Set(use.map(r => r.correct)).size < 2) throw new Error(`too few usable trials (${use.length}, or all answered alike)`);
      const res = FIT.fitPoints({ xs: use.map(r => r.x), rts: use.map(r => r.rt / 1000), corrects: use.map(r => r.correct), dim, levels: cond.levels[dim],
                                  tune: cond.fit.tune, draws: cond.fit.draws, chains: cond.fit.chains, target_accept: cond.fit.target_accept, plateau: cond.fit.plateau, seed: cond.fit.seed });
      Object.assign(out, { high: res.high, low: res.low, in_range: res.in_range ? 1 : 0, warnings: JSON.stringify(res.warnings), extra: JSON.stringify(res.extra), source: "fit" });
    } catch (e) {
      out.source = "provisional: " + String(e && e.message).slice(0, 160);
    }
    out.fit_ms = Math.round(performance.now() - t0);
    LV[dim] = { high: out.high, low: out.low, source: out.source };
    return out;
  };
  const pushFit = dim => timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", stimulus: "<p class='center'>Calculating… this takes a few seconds. Please wait.</p>",
    on_load: () => setTimeout(() => { const out = runFit(dim); window.__fit = Object.assign(window.__fit || {}, { [dim]: out }); jsPsych.finishTrial(out); }, 80) });   // 80 ms: let the line be drawn first

  blocks.forEach((b, bi) => {
    const what = b.dim === "colour" ? "colour" : "sound";
    timeline.push(page(`<p><b>Part ${bi + 1} of ${N_PARTS}: ${what}</b> (${b.cal.length} trials after the practice)</p>
      <p>On each trial you will first see two coloured squares and hear two speech sounds in background noise. Try to remember them. Then one colour will appear together with one sound.</p>
      <p><b>Did this colour AND this sound both appear a moment ago?</b></p>
      <p class='center'>Y = yes, both of them did. &nbsp;&nbsp;&nbsp;&nbsp; N = no, at least one of them is different.</p>
      <p>First, ${b.warm.length} practice trials with feedback. Then ${b.cal.length} trials without feedback.</p>
      <p>Answer as quickly and as accurately as you can.</p><p>Please press Y or N on EVERY trial, even when you are not sure. A trial without a response cannot be used.</p>
      <p>Press the space bar to begin.</p>`));
    b.warm.forEach((t, k) => pushTrial(t, k, true));
    timeline.push(page("<p class='center'>Practice done. From now on there is no feedback.</p><p class='center'>Press the space bar to continue.</p>"));
    b.cal.forEach((t, k) => pushTrial(t, k, false));
    pushFit(b.dim);
    if (bi === 0) timeline.push(page("<p class='center'>Part 1 is done. Take a short break if you like.</p><p class='center'>Press the space bar to continue.</p>"));
  });

  // ---- part 3: the double-factorial task with a retro-cue (SFT_WM_retrocue_EN.py run_sets) ----
  // One round = one study (two colours, two sounds) and then 16 questions about it. The 16 probes cover the nine pairings
  // of colour x sound (A = the studied one, H = clearly different, L = slightly different): AA x4 ("y"), the four with one
  // difference x2 each, the four with two differences x1 each ("n"). The lab shuffles the 16 per set; here the plan's order
  // is shuffled per participant, and `plan_probe` keeps the plan's number (it fixes the file and the noise seed).
  // H and L are THIS participant's levels from the two fits above (make_study_set, SFT_WM_nochange_EN.py:373):
  //   colour: the entry of the set's table nearest to the level (the table has a foil every 0.5 dE; first one on a tie);
  //   sound:  the foil consonant whose d' is nearest to the level (foil_for: first one on a tie), in the studied talker's voice.
  // Decided once, when part 3 starts; the generator's resolve_set is the same rule in Python and the converter checks every row with it.
  const nearest = (values, x) => { let best = 0; for (let i = 1; i < values.length; i++) if (Math.abs(values[i] - x) < Math.abs(values[best] - x)) best = i; return best; };
  const resolveSet = (st, lv) => {
    const out = { color1_target: st.color1_target, color2_target: st.color2_target, audio1_target_file: st.audio1_target_file, audio2_target_file: st.audio2_target_file };
    [1, 2].forEach(i => [["H", lv.de_h, lv.dp_h], ["L", lv.de_l, lv.dp_l]].forEach(([lev, de, dp]) => {
      const j = nearest(cond.dfp.de_grid, de);
      out[`color${i}_${lev}`] = st[`color${i}_grid`][j]; out[`color${i}_${lev}_de`] = st[`color${i}_grid_de`][j];
      const f = st[`audio${i}_foils`][nearest(st[`audio${i}_foils`].map(c => c[1]), dp)];
      out[`audio${i}_${lev}_foil`] = f[0]; out[`audio${i}_${lev}_dprime`] = f[1]; out[`audio${i}_${lev}_file`] = f[2];
    }));
    return out;
  };
  let RES = null, DFP_LV = null;
  const resolved = si => {
    if (!RES) {
      DFP_LV = FORCED_LEVELS ? { de_h: FORCED_LEVELS[0], de_l: FORCED_LEVELS[1], dp_h: FORCED_LEVELS[2], dp_l: FORCED_LEVELS[3], source: "test: levels given in the link" }
                             : { de_h: LV.colour.high, de_l: LV.colour.low, dp_h: LV.audio.high, dp_l: LV.audio.low, source: `colour ${LV.colour.source}; sound ${LV.audio.source}` };
      RES = dfpSets.map(st => resolveSet(st, DFP_LV));
      window.__dfp = { levels: DFP_LV, sets: RES };                // test hook
    }
    return RES[si];
  };
  const SET_KEYS = ["color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L", "audio1_target_file", "audio1_H_file", "audio1_L_file",
                    "audio2_target_file", "audio2_H_file", "audio2_L_file"];
  const lastDfp = () => jsPsych.data.get().filter({ task: "sft_dfp" }).last(1).values()[0];
  const RC = cond.retrocue;              // retro-cue: probe_form, cue_dur_s, cue_colour (the generator reads them from SFT_WM_retrocue_EN.py)
  const pushSet = (st, si) => {
    const fb = st.block === 0;
    const common = { task: "sft_dfp", block: st.block, set: st.set, snd_seed_s1: String(st.snd_seed_s1), snd_seed_s2: String(st.snd_seed_s2),
                     procedure: cond.procedure, shape1: st.shape1, shape2: st.shape2, kind1: st.kind1, kind2: st.kind2, probe_form: RC.probe_form, cue_dur: RC.cue_dur_s };
    // an interruption during the study makes all 16 probes of the set void (void_study = 1); one during a probe, that probe
    let studyVoid = "";
    timeline.push(hold(() => { scope = { void: "" }; studyVoid = ""; window.__study = `b${st.block}s${st.set}`; }));   // __study: test hook
    timeline.push(still(FIX, T.fix));
    // retro-cue: colour 1 in pair 1's shape, colour 2 in pair 2's; the two sound files are already mixed with their pair's noise kind
    timeline.push(still(stage(`<div class="patch left" id="study-left" data-shape="${st.shape1}" style="background:${st.color1_target};${SHAPE_CSS[st.shape1]}"></div>`), T.colour));
    timeline.push(still(stage(`<div class="patch right" id="study-right" data-shape="${st.shape2}" style="background:${st.color2_target};${SHAPE_CSS[st.shape2]}"></div>`), T.colour));
    [st.file_s1, st.file_s2].forEach(f => timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(f), choices: "NO_KEYS",
                                                          trial_duration: T.sound, prompt: stage("") }));
    shuffled(st.probes.length, (ORDER_SEED + 100 + si) >>> 0).map(i => st.probes[i]).forEach((q, k) => {
      // what this probe shows for this participant: the set's stimulus the plan names (col_key, snd_key), and its file
      const i = q.snd_key[5], lev = q.snd_level, ci = q.col_key[5];
      const shown = () => { const R = resolved(si);
        return { targetCol: R[q.col_key], targetAud: R[q.snd_key], probe_file: lev === "A" ? q.file : q.files[R[`audio${i}_${lev}_foil`]],
                 col_de: q.col_level === "A" ? 0 : R[`color${ci}_${q.col_level}_de`], snd_dprime: lev === "A" ? 0 : R[`audio${i}_${lev}_dprime`] }; };
      timeline.push(hold(() => { if (k === 0) { studyVoid = scope ? scope.void : ""; window.__study = null; } scope = { void: "" }; }));
      timeline.push(still(FIX, T.fix));
      // retro-cue: the cue interval, T.cue long for every cue type. valid / invalid: the grey shape on the centre and the
      // noise alone, both for the whole interval; none: the fixation cross stays and nothing is played. What was really
      // on the screen is read back from the page when the interval starts (cue_drawn) and its length is measured (cue_ms).
      let cueSeen = { drawn: "", t0: null, ms: null };
      const cueLook = () => { const el = document.getElementById("cue-shape");
                              const there = x => !!x && x.offsetWidth > 0 && x.offsetHeight > 0 && getComputedStyle(x).visibility !== "hidden";      // in the layout and not hidden
                              cueSeen = { drawn: there(el) ? el.dataset.shape : (there(document.querySelector(".fixmark")) ? "fixation" : ""), t0: performance.now(), ms: null };
                              window.__cue = { type: q.cue_type, drawn: cueSeen.drawn, colour: el ? getComputedStyle(el).backgroundColor : "" }; };     // __cue: test hook
      const cueEnd = () => { cueSeen.ms = cueSeen.t0 === null ? null : Math.round(performance.now() - cueSeen.t0); window.__cue = null; };
      if (q.cue_type === "none")
        timeline.push(Object.assign(still(FIX, T.cue), { on_load: cueLook, on_finish: cueEnd }));
      else
        timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(q.cue_file), choices: "NO_KEYS", trial_duration: T.cue, on_load: cueLook, on_finish: cueEnd,
                        prompt: stage(`<div class="patch centre" id="cue-shape" data-shape="${q.cue_shape}" style="background:${RC.cue_colour};${SHAPE_CSS[q.cue_shape]}"></div>`) });
      timeline.push({ type: SftProbePlugin, color: () => shown().targetCol, audio: () => snd(shown().probe_file), shape: q.probe_shape, probe_ms: T.probe, window_ms: T.window,
                      data: Object.assign({ probe: k + 1, plan_probe: q.probe, condition: q.condition, cond_name: q.cond_name, col_level: q.col_level, snd_level: q.snd_level,
                                            answer_same: q.answer_same, snd_seed_probe: String(q.snd_seed_probe),
                                            probed_pair: q.probed_pair, cue_type: q.cue_type, cue_pair: q.cue_pair, cue_shape: q.cue_shape, cue_kind: q.cue_kind,
                                            snd_seed_cue: String(q.snd_seed_cue), cue_file: q.cue_file, probe_shape: q.probe_shape, probe_kind: q.probe_kind }, common),
                      on_start: () => { window.__probe = { phase: "dfp", dim: `b${st.block}s${st.set}`, row: q.probe, trial: k + 1, answer_same: q.answer_same, cond_name: q.cond_name, cue_type: q.cue_type }; },   // test hook
                      on_finish: d => { window.__probe = null; d.key = d.response; d.correct = d.response === null ? null : ((d.response === "y") === (d.answer_same === 1) ? 1 : 0);
                                        d.cue_drawn = cueSeen.drawn; d.cue_ms = cueSeen.ms;
                                        const R = resolved(si); SET_KEYS.forEach(key => { d[key] = R[key]; }); Object.assign(d, shown());
                                        Object.assign(d, { dfp_de_h: DFP_LV.de_h, dfp_de_l: DFP_LV.de_l, dfp_dp_h: DFP_LV.dp_h, dfp_dp_l: DFP_LV.dp_l, levels_source: DFP_LV.source });
                                        stampRow(d, (scope && scope.void) || studyVoid); d.void_study = studyVoid ? 1 : 0; scope = null; } });
      if (fb)
        timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: T.feedback,
                        stimulus: () => { const d = lastDfp(); return stage(`<div class='fixmark small'>${d.void ? TXT.fb_void : d.response === null ? "No response" : d.correct ? "Correct" : "Wrong"}</div>`); } });
    });
  };
  if (dfpSets.length) {
    const nPrac = dfpSets.filter(st => st.block === 0).length, nMain = dfpSets.length - nPrac;
    timeline.push(page(`<p class='center'>Part 2 is done. Take a short break if you like.</p>
      <p><b>Part 3 of 3: the main task</b> (${nPrac ? `${nPrac} practice round${nPrac > 1 ? "s" : ""}, then ` : ""}${nMain} round${nMain === 1 ? "" : "s"})</p>
      <p>Each round starts the same way: two colours and two sounds to remember. ${RETRO_TEXT.study} Then you will answer ${D.probes_per_set} questions in a row about them.</p>
      <p>${RETRO_TEXT.cue}</p>
      <p>${RETRO_TEXT.answer}</p>
      <p class='center'>Both the same as what you just studied: press Y. &nbsp;&nbsp;&nbsp;&nbsp; Anything different: press N.</p>${RC.probe_form === "neutral" ? `
      <p>${RETRO_TEXT.neutral}</p>` : ""}
      <p>The colours and sounds to remember stay the same for all ${D.probes_per_set} questions of a round, and change with every new round.${nPrac ? " Feedback is shown during practice only." : ""}</p>
      <p>Press the space bar to begin.</p>`));
    dfpSets.forEach((st, si) => {
      if (st.block === 1 && (si === 0 || dfpSets[si - 1].block === 0))
        timeline.push(page(`<p class='center'>${nPrac ? "Practice done. From now on there is no feedback." : "There is no feedback in this part."}</p>
          <p class='center'>Answer as quickly and as accurately as you can.</p><p class='center'>Press the space bar to continue.</p>`));
      pushSet(st, si);
    });
  }

  // The last probe's own upload has to be through before the plugin sends the complete file and closes the session.
  if (onPavlovia) timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", stimulus: `<p class='center'>${TXT.saving}</p>`,
                                  on_load: () => { saver.current.then(() => jsPsych.finishTrial({ save_ok: saver.ok, save_fail: saver.fail })); } });
  if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "finish", participantId: PID });
  // the data are saved: from here the session counts as completed (a Prolific participant is sent back after this page)
  timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: FROM_PROLIFIC ? 3000 : 1500, on_start: () => { completed = true; },
                  stimulus: "<p class='center'>That is the end of the test. Thank you very much!</p>"
                    + (!FROM_PROLIFIC ? "" : PCODE ? `<p class='center'>You will now be taken back to Prolific. If that does not happen, use this link: <a href="${prolificUrl}" style="color:#9cf">${prolificUrl}</a></p>`
                                                   : "<p class='center'>Your Prolific ID has been recorded. You can close this window and go back to Prolific.</p>") });
  window.__nTrials = nTotal;             // test hook
  jsPsych.run(timeline);
});
