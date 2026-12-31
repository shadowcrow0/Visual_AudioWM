/* Online GRT WITH A RETRO-CUE (jsPsych 7.3.4): GRTv3_retrocue_EN.py as a page. Mouse practice, colour calibration
 * (72 trials), sound calibration (72), then the lab program's practice (15 trials with the cue and feedback) and its
 * main blocks (with the cue, no feedback) at the participant's own levels.
 *
 * The third online GRT program (researcher, 2026-12-31, DECISIONS 55). It began as a copy of online/grt_nocue/
 * experiment.js and is a SEPARATE program from here on: a change to one is not a change to the other.
 * What differs from grt_nocue:
 *   * a studied item also has a SHAPE (square or circle) and a KIND OF NOISE (steady or pulsing). The four
 *     combinations are dealt to the four items anew on every trial (item_shape, item_kind);
 *   * after the mask, once the start circle is held, a CUE interval of timing.cue_dur follows: a grey shape on the
 *     screen centre and a noise without speech, which fit exactly one studied item (cue_type "valid": the probed item;
 *     "invalid": another one, relation 1 / 2 / 3), or the fixation cross and no sound ("none"). Calibration and mouse
 *     practice trials are all "none". The button has to stay down on the centre through the cue; a hold lost there is
 *     counted (hold_broken), the response screen comes all the same;
 *   * then the response screen of grt_nocue: the probe on the centre (its colour, its sound) and four EMPTY frames;
 *     the answer is the corner where that item was studied. How the probe is drawn is constants.PROBE_FORM
 *     ("as_studied": in the item's shape and with its kind of noise; "neutral": a diamond and steady noise);
 *     calibration and mouse practice always use constants.PREMAIN_PROBE_FORM;
 *   * the session does not end with the calibration: practice and main blocks follow. Their trials are scored
 *     correct / intrusion (the corner of the CUED item on an invalid trial) / other / noresp and Psi is not told.
 *     The two colours are looked up in the lab's table for the estimated arc lengths; the two SNR levels are the
 *     pre-mixed levels NEAREST to the estimates (the page cannot mix; main_snr_hi / main_snr_lo).
 * `opt_perm` (slot -> item) is `quad_content` (corner -> studied item), as in grt_nocue.
 *
 * Mouse handling, full screen and zoom, the upload after every trial and Prolific are grt_nocue's (and grt_calib's).
 * Rules shared with grt_calib are cited as GRTv3_ada_EN.py:line, as they were there. The numbers themselves
 * (durations, sizes, grids, proportions of the kinds of trial, texts) are NOT written here:
 * online/make_grt_retrocue_stimuli.py reads them out of GRTv3_retrocue_EN.py into conditions.json.
 * The sounds are pre-mixed by the lab's mixer; the browser plays files and never mixes.
 *
 * URL parameters:  ?participant=ID   optional; the public link carries none and the page then makes P<date>_<time>
 *                  ?order_seed=N     fixes every random draw of the session (default: drawn at random and logged)
 *                  ?skipcheck=1      no headphone check (the two yes/no questions stay)  (testing only)
 *                  ?maxtrials=N      only N trials per block (each calibration, both practices, every main block)  (testing only; logged as test_maxtrials)
 *                  ?speed=K          all durations divided by K, except the answer limit  (testing only; logged as test_speed)
 * One data row per working-memory trial (task = "wm"); the columns are listed in README.md.
 * Seeds are STRINGS everywhere: a 63-bit integer stored as a JavaScript number is rounded and cannot rebuild a sound. */

const params = new URLSearchParams(window.location.search);
const SKIP_CHECK = params.get("skipcheck") === "1";
const MAX_TRIALS = params.get("maxtrials") ? parseInt(params.get("maxtrials")) : null;
const SPEED = params.get("speed") ? Math.max(1, parseFloat(params.get("speed"))) : 1;
const ORDER_SEED = params.get("order_seed") ? (parseInt(params.get("order_seed")) >>> 0) : (Math.floor(Math.random() * 4294967296) >>> 0);
const HP_PASS = 5;
const BAD_IDS = ["", "test", "anon", "participant", "id", "xx"];
const onPavlovia = typeof jsPsychPavlovia !== "undefined";
// ---- Prolific (version 7; researcher, 2026-12-17, DECISIONS 43; the same as online/sft_calib/experiment.js) ----
// A study link from Prolific carries  ?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}} .
// The page records the three values and, once the session is finished and saved, sends the participant back with the
// plan's completion code (cond.prolific). A participant who did not come from Prolific has none of them and sees no difference.
const PROLIFIC = { pid: params.get("PROLIFIC_PID") || "", study: params.get("STUDY_ID") || "", session: params.get("SESSION_ID") || "" };
const FROM_PROLIFIC = PROLIFIC.pid !== "";
const PROLIFIC_RETURN = "<p class='center'>To end your participation, please go back to Prolific and <b>return your submission</b> (\"Stop without completing\").</p>";
// Pavlovia's plugin asks "leave this page?" on every unload and never takes that question back (its _finish removes a
// listener it did not keep). Once the data are saved and the page itself sends the participant on, the question is
// wrong: this listener is registered first and silences the others from then on.
let leaving = false;
window.addEventListener("beforeunload", e => { if (leaving) e.stopImmediatePropagation(); }, true);

// ---- self-check: say what is wrong instead of showing an empty page (as in online/calib_pilot/experiment.js) ----
function fatal(what) {
  fatal.shown = true;                    // nothing may draw over this screen: bundles that are still arriving used to put the loading line back
  document.body.innerHTML = `<div class="fatal"><p><b>The session could not start.</b></p><p>${what}</p>
    <p>Nothing has been recorded. Please send this message to the researcher.</p></div>`;
  throw new Error("grt_retrocue: " + what.replace(/<[^>]+>/g, ""));
}
const LIBS = [["js/jspsych.js", typeof initJsPsych], ["js/plugin-html-keyboard-response.js", typeof jsPsychHtmlKeyboardResponse],
              ["js/plugin-audio-keyboard-response.js", typeof jsPsychAudioKeyboardResponse], ["js/plugin-preload.js", typeof jsPsychPreload]];
// The plugins are built on jsPsych itself, so when js/jspsych.js is the broken one they all fail with it: name only the cause.
// psi.js stands alone and is named whenever it is the one that is missing.
const BROKEN = (LIBS[0][1] === "undefined" ? [LIBS[0][0]] : LIBS.filter(([, t]) => t === "undefined").map(([f]) => f))
  .concat(typeof GrtPsi === "undefined" ? ["psi.js"] : []);
if (BROKEN.length) fatal(`These program files are missing or incomplete on the server: <code>${BROKEN.join("</code>, <code>")}</code>.`);

function loadJson(name) {
  return fetch(name).then(r => { if (!r.ok) throw new Error(`<code>${name}</code> (the server answered ${r.status})`); return r.text(); })
    .then(txt => { try { return JSON.parse(txt); } catch (e) { throw new Error(`<code>${name}</code> (incomplete: ${txt.length} characters arrived)`); } },
          e => { throw (String(e.message).startsWith("<code>") ? e : new Error(`<code>${name}</code> (${e.message})`)); });
}

// Seeded generator (mulberry32, the one calib_pilot shuffles with) so that every draw of a session can be rebuilt from
// order_seed and the answers. The lab program draws from numpy's unseeded default_rng (GRTv3_ada_EN.py:432).
function makeRng(seed) {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const int = n => Math.floor(rnd() * n);
  const perm = n => { const idx = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = int(i + 1); [idx[i], idx[j]] = [idx[j], idx[i]]; } return idx; };
  return { rnd, int, perm };
}

// ---- participant id: no questions are asked (as in calib_pilot; the code is assigned when the file is converted) ----
function participantId() {
  const given = (params.get("participant") || "").trim();
  if (/^[A-Za-z0-9_-]+$/.test(given) && !BAD_IDS.includes(given.toLowerCase())) return { participant: given, id_source: "link" };
  const d = new Date(), z = n => String(n).padStart(2, "0");
  return { participant: `P${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`, id_source: "generated" };
}

const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

Promise.resolve(participantId()).then(who => {
  const PID = who.participant;
  window.__pid = PID;                    // test hook
  const hooks = { row: null, end: null, done: null };   // filled in once the plan has arrived (the saver, the full-screen guard, the return to Prolific)
  const jsPsych = initJsPsych({
    on_data_update: d => { if (hooks.row) hooks.row(d); },
    on_finish: () => {
      if (hooks.end) hooks.end();            // the full-screen guard stands down before full screen is left
      if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
      if (!onPavlovia) {
        const csv = jsPsych.data.get().csv();
        const pre = document.createElement("pre"); pre.id = "jspsych-data"; pre.textContent = csv; document.body.appendChild(pre);
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `${PID}_grt_retrocue.csv`;
        a.textContent = "Download the data file"; a.style.cssText = "display:block;color:#cfe6ff;font-size:24px;margin:40px";
        document.body.appendChild(a);
      }
      if (hooks.done) hooks.done();          // back to Prolific, if the session came from there and ran to its end
    }
  });
  window.jsPsychInstance = jsPsych;      // test hook

  const BYTES = {};                      // wav name -> Uint8Array: decoded only when a trial needs the file
  const URLS = {};                       // headphone tones and pictures as Blob URLs (played / shown by the browser directly)
  const b64bytes = (b64) => { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
  const say = (html) => { if (!fatal.shown) document.body.innerHTML = `<p style='font-size:22px;margin:40px'>${html}</p>`; };
  say("Loading…");

  loadJson("conditions.json").catch(e => fatal(`This file could not be loaded: ${e.message}.`)).then(cond => {
    const groups = Object.keys(cond.bundle_groups).filter(g => !(SKIP_CHECK && g === "hp"));
    let arrived = 0;
    const tick = () => say(`Loading the sounds: ${arrived} of ${groups.length} files. This can take a minute or two; please wait…`);
    tick();
    return Promise.all(groups.map(g => loadJson(`bundles/stim_${g}.json`).then(b => {
      Object.entries(b).forEach(([name, b64]) => {
        const bytes = b64bytes(b64);
        if (g === "hp") URLS[name] = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
        else BYTES[name] = bytes;
      });
      arrived++; tick();
    }))).catch(e => fatal(`This file could not be loaded: ${e.message}.`)).then(() => cond);
  }).then(cond =>
    // psi.js computes in WebAssembly (version 5); the module inside it has to be instantiated before the first use
    GrtPsi.ready.then(() => cond, e => fatal(`The calibration procedure could not be started in this browser (WebAssembly): ${esc(e && e.message)}.`))
  ).then(cond => {
    // every file the plan names must have arrived (a bundle replaced by an older or different one would otherwise only
    // show up as silence in the middle of the session)
    const C = cond.constants, T = cond.timing, GEO = cond.geometry, S = cond.sound, MOUSE = cond.mouse;
    const wantSnd = S.levels.concat(S.pulsing.levels).flatMap(lv => lv.hi.concat(lv.lo))
      .concat(S.fixed.samples, S.pulsing.fixed, S.mask.samples, S.kinds.flatMap(k => S.cue.samples[k])).map(s => s.file);
    const wantUrl = SKIP_CHECK ? [] : cond.headphone_check.flatMap(t => t.files);       // no pictures on this page
    const lost = wantSnd.filter(f => !BYTES[f]).concat(wantUrl.filter(f => !URLS[f]));
    if (lost.length) fatal(`${lost.length} of the ${wantSnd.length + wantUrl.length} sounds are not in the uploaded <code>bundles/</code> files (first one: <code>${lost[0]}</code>).`);

    // ---- the two Psi objects, as AGRTHandler builds them (GRTv3_ada_EN.py:994-997, AGRT.py:307-316) ----
    say("Preparing…");
    let psiCol, psiSnd;
    try {
      // the module inside psi.js must be the one the plan was made with (the generator reads its checksum out of psi.js)
      if (GrtPsi.WASM_SHA256 !== cond.psi.wasm_sha256) throw new Error("psi.js carries another WebAssembly module than the plan names");
      psiCol = GrtPsi.makeDimension(cond.psi.colour.range, cond.psi.colour.steps, cond.psi.lapse, cond.psi.colour.beta_range);
      psiSnd = GrtPsi.makeDimension(cond.psi.sound.range, cond.psi.sound.steps, cond.psi.lapse, cond.psi.sound.beta_range);
      // The grid must be the lab's grid to the last bit, and the first proposal the one the lab's Python makes:
      // otherwise this browser's arithmetic is not what the port was tested with, and the session would not be comparable.
      [[psiCol, cond.psi.colour, "colour"], [psiSnd, cond.psi.sound, "sound"]].forEach(([p, ref, name]) => {
        if (p.x.length !== ref.x.length || ref.x.some((v, i) => v !== p.x[i])) throw new Error(`the ${name} grid differs from the plan`);
        if (p.nextIntensityIndex !== ref.first_index) throw new Error(`the first ${name} level is grid point ${p.nextIntensityIndex}, the plan expects ${ref.first_index}`);
      });
    } catch (e) { fatal(`The calibration procedure could not be set up in this browser: ${esc(e.message)}.`); }
    const AC = jsPsych.pluginAPI.audioContext();
    if (!AC) fatal("This browser cannot play the sounds (no Web Audio). Please use a current version of Chrome, Edge or Firefox.");
    window.__psi = { col: psiCol, snd: psiSnd };   // test hook
    window.__hp = cond.headphone_check;            // test hook: lets an automated driver answer the headphone check
    document.body.innerHTML = "";

    const N_COL = MAX_TRIALS === null ? C.N_ADAPT_COL : Math.min(MAX_TRIALS, C.N_ADAPT_COL);
    const N_SND = MAX_TRIALS === null ? C.N_ADAPT_SND : Math.min(MAX_TRIALS, C.N_ADAPT_SND);
    const RNG = makeRng(ORDER_SEED);
    // target_serial: each of the four serial positions equally often per block, in random order (GRTv3_ada_EN.py:467-470).
    // The plan is drawn for the full block length even when a test shortens the block, so a seed means one order.
    const serialPlan = n => RNG.perm(n).map(i => i % 4);
    const PLAN = { adapt_col: serialPlan(C.N_ADAPT_COL), adapt_snd: serialPlan(C.N_ADAPT_SND) };
    // Practice for handling the mouse (the lab's N_MOUSE_PRACTICE, GRTv3_ada_EN.py:497): drawn after the two blocks' plans.
    const N_PRAC = MAX_TRIALS === null ? cond.practice.n : Math.min(MAX_TRIALS, cond.practice.n);
    PLAN.practice_mouse = serialPlan(cond.practice.n);
    // ---- the practice and the main blocks: the plan of GRTv3_retrocue_EN.py (practice_plan, PER_CELL, blocks) ----
    // practice: cond.practice_wm.n of the 16 item x serial-position cells, each at most once, the three kinds of trial
    // in about the proportions of the main blocks (15 -> 7 valid, 4 invalid, 4 none); an invalid trial's relation at random.
    const MAIN = cond.main, CUE_TYPES = ["valid", "invalid", "none"];
    function practicePlan() {
      const n = cond.practice_wm.n, mix = C.CUE_MIX, tot = mix.valid + mix.invalid + mix.none;
      const cells = RNG.perm(16).slice(0, n).map(i => [i >> 2, i & 3]);
      const nInv = Math.round(n * mix.invalid / tot), nNone = Math.round(n * mix.none / tot);
      const types = new Array(n - nInv - nNone).fill("valid").concat(new Array(nInv).fill("invalid"), new Array(nNone).fill("none"));
      const plan = types.map((ty, i) => ({ cue_type: ty, item: cells[i][0], relation: ty === "invalid" ? 1 + RNG.int(3) : 0, serial: cells[i][1] }));
      return RNG.perm(n).map(i => plan[i]);
    }
    // main: every block holds block_size / 16 trials of every item x serial-position cell AND the same number of each
    // kind of trial. per_cell (18 / 9 / 9) does not divide by the lab's 4 blocks: the remainders go to consecutive
    // blocks, valid first, and the block a cell starts at moves with the cell. An invalid trial cues each of the three
    // other items equally often per cell (relation 1, 2, 3), in a random order over the blocks. The plan is built for
    // ALL the lab's blocks; the session runs the first MAIN.blocks of them.
    function mainPlan() {
      const nb = MAIN.lab_blocks, blocks = Array.from({ length: nb }, () => []);
      for (let it = 0; it < 4; it++) for (let sp = 0; sp < 4; sp++) {
        let first = it + sp;
        CUE_TYPES.forEach(ty => {
          const n = MAIN.per_cell[ty];
          const rels = ty === "invalid" ? RNG.perm(n).map(i => 1 + i % 3) : new Array(n).fill(0);
          for (let b = 0; b < nb; b++) {
            const k = Math.floor(n / nb) + (((b - first) % nb + nb) % nb < n % nb ? 1 : 0);
            for (let i = 0; i < k; i++) blocks[b].push({ cue_type: ty, item: it, relation: rels.pop(), serial: sp });
          }
          first += n % nb;
        });
      }
      if (blocks.some(b => b.length !== MAIN.block_size)) throw new Error("the main plan does not fill its blocks");
      return blocks.map(b => RNG.perm(b.length).map(i => b[i]));
    }
    PLAN.practice = practicePlan();
    PLAN.main = mainPlan();
    window.__plan = PLAN;                    // test hook
    const N_PRW = MAX_TRIALS === null ? cond.practice_wm.n : Math.min(MAX_TRIALS, cond.practice_wm.n);
    const N_BLOCK = MAX_TRIALS === null ? MAIN.block_size : Math.min(MAX_TRIALS, MAIN.block_size);
    const N_ADAPT = C.N_ADAPT_COL + C.N_ADAPT_SND;
    // the participant's own levels, set by the last calibration trial (answered() below)
    const FINAL = { ready: false, arc: null, hex: null, snr: null, k: null, snr_exact: null };
    // colour_for of the lab program: the entry of its table nearest to the arc length
    const LUT = cond.colour.lut, LUT_HEX = cond.colour.lut_hex;
    const colourFor = arc => LUT_HEX[Math.min(LUT_HEX.length - 1, Math.max(0, Math.round((arc - LUT.arc_min) / LUT.step)))];
    let practiceCorrect = 0, practiceRun = 0;

    // ---- full screen and zoom (version 4; researcher, 2026-12-17: full screen is required, zooming is not allowed) ----
    // What a page can and cannot do about the two:
    //  * Full screen can only be entered on a click or a key press, and the participant can always leave it (Esc). So
    //    the page asks for it on a button, and whenever it is lost a cover with that button comes up.
    //  * Zoom cannot be switched off. The page swallows the shortcuts it is allowed to (Ctrl / Cmd with + and -, Ctrl with
    //    the wheel, a pinch on a trackpad), and it LOOKS: a pinch zoom must be 1; the viewport's size and
    //    devicePixelRatio must stay what they were when full screen was entered; and where the browser shows its zoom
    //    (Chrome, Edge, Safari: the window's outer size over its inner size) that must be 100 %. Firefox does not show
    //    it: there only a CHANGE after the start is seen, and the participant is asked to press Ctrl+0 first.
    // While the cover is up no key and no click reaches the task. A working-memory trial during which it came up is
    // finished but marked void (it is not given to Psi), and the next trial does not start before the cover is gone.
    const DISP = cond.display;
    const guard = { armed: false, active: false, shown: "", why: "", base: null, fs_exits: 0, zoom_events: 0, onTrip: null, el: null, timer: null };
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
    window.__zoomBad = zoomBad;              // test hook
    function showCover(why) {
      guard.shown = why;
      if (!guard.el) { guard.el = document.createElement("div"); guard.el.id = "guard"; }
      if (!guard.el.isConnected) document.body.appendChild(guard.el);
      if (!why) { guard.el.style.display = "none"; guard.el.innerHTML = ""; return; }
      guard.el.innerHTML = `<div class='labtext'>${esc(why === "fullscreen" ? cond.text.fs_lost : cond.text.zoom_lost)}</div>`
        + (why === "fullscreen" ? `<p><button id='fs-back' class='fsbtn'>${esc(cond.text.fs_button)}</button></p>` : "");
      guard.el.style.display = "flex";
      const b = document.getElementById("fs-back");
      if (b) b.addEventListener("click", () => askFs().then(() => setTimeout(guardCheck, 200)));
    }
    function guardCheck() {
      if (!guard.armed) return;
      const z = zoomBad();
      const why = (DISP.require_fullscreen && !inFs()) ? "fullscreen" : z ? "zoom" : "";
      if (why && !guard.active) {            // it has just been lost
        guard.active = true; guard.why = why;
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

    // ---- every finished trial is sent to Pavlovia at once (version 4; researcher, 2026-12-17) ----
    // Until version 3 the data left the browser once, at the end: a participant who closed the page, or whose last
    // upload failed, left nothing. Now, after every working-memory trial, everything recorded so far is sent, always
    // under the SAME file name (<experiment>_<id>_SESSION_<start>_trials.csv), so that the server keeps one file per
    // session, each upload replacing the one before. The request is the one Pavlovia's own plugin makes for the final
    // file (jspsych-7-pavlovia-2022.1.1.js, _uploadData: POST .../sessions/<token>/results with key and value), under
    // the plugin's own condition: the experiment is RUNNING and this is not a pilot run. In a pilot run, or without
    // Pavlovia, nothing is sent trial by trial; the complete file is offered for download at the end as before.
    // One upload at a time; a trial that ends while one is on its way marks the data as newer and one more follows.
    // A failed upload is counted and the next trial tries again with everything; it never stops the session.
    // The complete file is still saved at the end by the plugin itself, under its own name.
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
      const rows = jsPsych.data.get().count();
      const form = new FormData(); form.append("key", saver.key); form.append("value", jsPsych.data.get().csv());
      const url = c.pavlovia.URL + "/api/v2/experiments/" + c.gitlab.projectId + "/sessions/" + c.session.token + "/results";
      saver.current = fetch(url, { method: "POST", mode: "cors", cache: "no-cache", credentials: "same-origin", redirect: "follow", referrerPolicy: "no-referrer", body: form })
        .then(r => r.json()).then(j => { if (j && j.error) throw new Error(typeof j.error === "string" ? j.error : JSON.stringify(j.error)); saver.ok++; saver.last_rows = rows; saver.last_ms = Math.round(performance.now() - t0); return true; })
        .catch(e => { saver.fail++; saver.last_error = String(e && e.message).slice(0, 120); return false; })
        .then(ok => { saver.busy = false; return saver.dirty ? saveNow() : ok; });
      return saver.current;
    }
    hooks.row = d => { if (d.task === "wm") saveNow(); };
    window.__saver = saver;                  // test hook

    // ---- Prolific (version 7) ----
    // A session that ran to its end and whose data are saved goes back to Prolific with the plan's completion code
    // (set in the generator: every Prolific study has its own). A session that ends early (a requirement answered "no",
    // no mouse, the headphone check failed) is told to return the submission; it gets no code. If the plan has no code
    // yet, the last page says so and the participant is not sent anywhere.
    const PCODE = (cond.prolific && cond.prolific.completion_code) || "";
    const prolificUrl = "https://app.prolific.com/submissions/complete?cc=" + encodeURIComponent(PCODE);
    let completed = false;
    hooks.done = () => {
      if (!FROM_PROLIFIC || !completed || !PCODE) return;
      window.__prolific = { url: prolificUrl };          // test hook
      setTimeout(() => { leaving = true; window.location.href = prolificUrl; }, onPavlovia ? 0 : 1500);   // local run: the data file is on the page first
    };
    const endEarly = html => jsPsych.endExperiment(html + (FROM_PROLIFIC ? PROLIFIC_RETURN : ""));

    jsPsych.data.addProperties({ native_english: "", wired_headphones: "", night_light_off: "", uses_mouse: "", mouse_check_ms: "", mouse_check_refused: "",
                                 fs_gate_ms: "", fs_gate_clicks: "", dpr_start: "", screen_w: "", screen_h: "" });
    jsPsych.data.addProperties({ participant: PID, id_source: who.id_source, design: cond.design, version: cond.version, built: cond.built,
                                 order_seed: String(ORDER_SEED), test_maxtrials: MAX_TRIALS === null ? "" : MAX_TRIALS, test_speed: SPEED === 1 ? "" : SPEED,
                                 user_agent: navigator.userAgent, psi_engine: GrtPsi.engine + ":" + GrtPsi.WASM_SHA256.slice(0, 12),
                                 prolific_pid: PROLIFIC.pid, prolific_study_id: PROLIFIC.study, prolific_session_id: PROLIFIC.session });

    // ---- sounds: which pre-mixed sample plays ----
    // The lab mixes a new noise sample for every presentation. Here each signed level has a fixed set (3 samples) and
    // every trial draws from it AT RANDOM, without replacement within the trial: a trial plays at most three sounds of
    // one signed level (two studied items + the probe), so no two presentations of a trial share a waveform. From
    // one trial to the next the draw is independent, so the same sample can come back at once (researcher's choice,
    // 2026-12-07: 3 samples, random, instead of 6 in rotation).
    let drawn = {};                          // this trial's shuffled order per pool; emptied by prepareTrial
    function take(key, samples, n) {
      const q = drawn[key] || (drawn[key] = { order: RNG.perm(samples.length), at: 0 });
      if (q.at + n > samples.length) throw new Error(`pool ${key} has ${samples.length} samples, the trial needs more`);
      const out = [];
      for (let i = 0; i < n; i++) out.push(samples[q.order[q.at++]]);
      return out;
    }
    const half = cond.psi.sound.steps / 2;
    // The pre-mixed samples of one signed level of the sound grid (grid point k: k >= half is a positive SNR, "hi";
    // k and its mirror 2 * half - 1 - k share one magnitude) in one kind of noise: [name of the pool, its samples].
    const levelPool = (k, kind) => {
      const lv = (kind === "pulsing" ? S.pulsing.levels : S.levels)[k >= half ? k - half : half - 1 - k], key = k >= half ? "hi" : "lo";
      return [`${kind}_${lv.j}${key}`, lv[key]];
    };
    const fixedPool = kind => kind === "pulsing" ? ["pfix", S.pulsing.fixed] : ["fix", S.fixed.samples];
    const decoded = {};
    const buffer = name => decoded[name] || (decoded[name] = AC.decodeAudioData(BYTES[name].slice().buffer));

    // ---- one trial's content: GRTv3_retrocue_EN.py, 'Begin Routine' of the study list and of the response screen ----
    function prepareTrial(phase, n, block) {
      // practice_mouse: a colour-block trial at one of the two ends of the colour grid; Psi is not asked
      const prac = phase === "practice_mouse", calib = prac || phase === "adapt_col" || phase === "adapt_snd";
      const colBlock = prac || phase === "adapt_col";
      drawn = {};
      let s, kHi, kLo;
      if (calib) {
        const psi = colBlock ? psiCol : psiSnd;
        const k = prac ? (RNG.int(2) ? cond.practice.k_hi : cond.practice.k_lo) : psi.nextIntensityIndex, x = prac ? psiCol.x[k] : psi.nextIntensity;
        s = { phase, block: "", block_trial: n + 1, trial_i: prac ? n - cond.practice.n : (colBlock ? 0 : C.N_ADAPT_COL) + n, target_serial: PLAN[phase][n], k, adapt_x: x,
              cue_type: "none", relation: 0 };
        let cb, sb;
        if (colBlock) {
          s.colour_arc = [-Math.abs(x), Math.abs(x)];
          s.colour_hex = [cond.colour.lo_hex[k], cond.colour.hi_hex[k]];
          s.snr = [C.ADAPT_FIX_SNR, C.ADAPT_FIX_SNR];
          cb = x > 0 ? 1 : 0; sb = RNG.int(2);
        } else {
          s.snr = [Math.abs(x), -Math.abs(x)];
          s.colour_arc = [C.ADAPT_FIX_ARC, C.ADAPT_FIX_ARC];
          s.colour_hex = [cond.colour.fixed_hex, cond.colour.fixed_hex];
          sb = x > 0 ? 0 : 1; cb = RNG.int(2);
          kHi = k >= half ? k : 2 * half - 1 - k; kLo = 2 * half - 1 - kHi;      // +|x| and -|x|
        }
        s.target_item = cb + 2 * sb;
        s.labels = [0, 1, 2, 3].map(it => s.snr[C.ITEM_SNR[it]] > 0 ? C.SND_LABELS[0] : C.SND_LABELS[1]);   // not shown here; kept for the data columns
      } else {
        // practice and main: the plan's kind of trial, probed item and serial position, at the participant's own levels
        if (!FINAL.ready) throw new Error("the calibration has not set the levels");
        const p = phase === "practice" ? PLAN.practice[n] : PLAN.main[block][n];
        s = { phase, block: phase === "main" ? block + 1 : "", block_trial: n + 1,
              trial_i: N_ADAPT + (phase === "main" ? cond.practice_wm.n + block * MAIN.block_size + n : n),
              target_serial: p.serial, k: null, adapt_x: null, cue_type: p.cue_type, relation: p.relation, target_item: p.item };
        s.colour_arc = FINAL.arc.slice(); s.colour_hex = FINAL.hex.slice(); s.snr = FINAL.snr.slice();
        kHi = FINAL.k[0]; kLo = FINAL.k[1];
        s.labels = [0, 1, 2, 3].map(it => C.SND_LABELS[C.ITEM_SNR[it]]);                                    // item 0, 1 = hi_snr([bi]); 2, 3 = lo_snr([pi])
      }
      // shape and kind of noise of the four items: the four combinations, in a new order on every trial
      s.item_feat = RNG.perm(4);
      s.item_shape = s.item_feat.map(f => C.SHAPES[f & 1]);
      s.item_kind = s.item_feat.map(f => C.NOISE_KINDS[f >> 1]);
      const poolOf = (it, kind) => colBlock ? fixedPool(kind) : levelPool(C.ITEM_SNR[it] === 0 ? kHi : kLo, kind);
      s.item_snd = [0, 1, 2, 3].map(it => { const [key, samples] = poolOf(it, s.item_kind[it]); return take(key, samples, 1)[0]; });   // index = item 0..3
      s.item_hex = [s.colour_hex[0], s.colour_hex[1], s.colour_hex[0], s.colour_hex[1]];
      s.quad_content = RNG.perm(4);                                          // quadrant (UR, UL, BL, BR) -> item
      s.target_quad = s.quad_content.indexOf(s.target_item);
      s.time_perm = RNG.perm(4);                                             // quadrant -> serial position, target at target_serial
      const i = s.time_perm.indexOf(s.target_serial);
      [s.time_perm[i], s.time_perm[s.target_quad]] = [s.time_perm[s.target_quad], s.time_perm[i]];
      s.mask_vis_seed = Math.floor(RNG.rnd() * 4294967296) >>> 0;
      s.mask_snd = take("mask", S.mask.samples, 1)[0];
      // ---- the cue: the item it fits (none on a trial without a cue), its shape in grey, its kind of noise without speech ----
      s.cue_valid = s.cue_type === "valid" ? 1 : s.cue_type === "invalid" ? 0 : "";
      s.cued_item = s.cue_type === "none" ? null : (s.target_item ^ s.relation);
      s.cue_idx = s.cued_item === null ? null : s.quad_content.indexOf(s.cued_item);
      s.cue_shape = s.cued_item === null ? "" : s.item_shape[s.cued_item];
      s.cue_kind = s.cued_item === null ? "" : s.item_kind[s.cued_item];
      s.cue_snd = s.cued_item === null ? null : take("cue_" + s.cue_kind, S.cue.samples[s.cue_kind], 1)[0];
      // ---- the probe: the TARGET's colour and level; its shape and kind of noise by the probe form ----
      s.probe_form = calib ? C.PREMAIN_PROBE_FORM : C.PROBE_FORM;
      s.probe_shape = s.probe_form === "as_studied" ? s.item_shape[s.target_item] : "diamond";
      s.probe_kind = s.probe_form === "as_studied" ? s.item_kind[s.target_item] : "steady";
      s.cue_color = s.item_hex[s.target_item];                               // the name of grt_calib's column: the PROBE's colour
      const [pk, ps] = poolOf(s.target_item, s.probe_kind);
      s.probe_snd = take(pk, ps, 1)[0];                                      // a sample of its own, never a studied one
      s.opt_perm = s.quad_content.slice();                                   // the "option" at a corner is the item that was studied there
      return s;
    }

    // ---- one trial on screen: study (:1311-1639) -> mask (:1700-1802) -> start circle held -> response screen (probe + four frames) -> feedback ----
    const SLOTS = GEO.names;                                                 // ['UR', 'UL', 'BL', 'BR'], the order of POS
    function runTrial(el, s, done) { guard.whenClear().then(() => runTrialNow(el, s, done)); }   // never under the cover
    function runTrialNow(el, s, done) {
      const vw = window.innerWidth, vh = window.innerHeight;
      // Degrees -> pixels. The lab's value where the window allows it; otherwise as large as lets the framed corners fit.
      const need = 2 * (GEO.ecc + GEO.fb_frame[1] / 2) + 0.6;
      const ppd = Math.min(GEO.px_per_deg_lab, vh / need, vw / need);
      el.innerHTML = "<div id='stage'></div>";
      const stage = el.firstChild;
      const add = (tag, x, y, w, h, css) => {          // centre (x, y) in degrees, y upwards as in PsychoPy
        const e = document.createElement(tag);
        e.style.cssText = `left:${vw / 2 + x * ppd - w * ppd / 2}px;top:${vh / 2 - y * ppd - h * ppd / 2}px;width:${w * ppd}px;height:${h * ppd}px;${css || ""}`;
        stage.appendChild(e); return e;
      };
      const show = (...es) => es.forEach(e => { e.style.visibility = "visible"; });
      const hide = (...es) => es.forEach(e => { e.style.visibility = "hidden"; });
      const sq = GEO.square, P = GEO.pos;
      // fixation cross (PsychoPy 'cross': two bars, 1/5 of the size thick)
      const fix = [add("div", 0, 0, GEO.fixation, GEO.fixation / 5, "background:#fff"), add("div", 0, 0, GEO.fixation / 5, GEO.fixation, "background:#fff")];
      // a studied item: a square of side sq or a circle of radius circle_radius, in the item's colour
      const shaped = (shape, x, y, colour) => shape === "circle" ? add("div", x, y, 2 * GEO.circle_radius, 2 * GEO.circle_radius, `background:${colour};border-radius:50%`)
        : shape === "diamond" ? add("div", x, y, GEO.diamond_side, GEO.diamond_side, `background:${colour};transform:rotate(45deg)`)
        : add("div", x, y, sq, sq, `background:${colour}`);
      const study = P.map((p, q) => shaped(s.item_shape[s.quad_content[q]], p[0], p[1], s.item_hex[s.quad_content[q]]));
      // visual mask: a 32 x 32 texture of uniform grey levels per corner, not interpolated (:964-970, :1282-1284)
      const mrng = makeRng(s.mask_vis_seed);
      const masks = C.MASK_VISUAL ? P.map(p => {
        const c = add("canvas", p[0], p[1], GEO.mask_size, GEO.mask_size); c.width = c.height = GEO.mask_tex_n;
        const ctx = c.getContext("2d"), img = ctx.createImageData(c.width, c.height);
        for (let i = 0; i < c.width * c.height; i++) { const g = Math.round(255 * mrng.rnd()); img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g; img.data[4 * i + 3] = 255; }
        ctx.putImageData(img, 0, 0); return c;
      }) : [];
      // the response screen: the probe's colour on the screen centre, and an empty frame at each of the four study positions
      const probeSq = shaped(s.probe_shape, 0, 0, s.cue_color);
      // the cue: the cued item's shape in grey on the screen centre (a trial without a cue shows the fixation cross instead)
      const cueEl = s.cue_shape ? shaped(s.cue_shape, 0, 0, GEO.cue_grey) : null;
      const frames = P.map(p => add("div", p[0], p[1], sq, sq, `border:${GEO.frame_line}px solid #fff`));
      const fbFrame = P.map(p => add("div", p[0], p[1], GEO.fb_frame[0], GEO.fb_frame[1], `border:${GEO.fb_frame_line}px solid #fff`));
      const fbText = add("div", 0, 0, 0, 0, `width:auto;height:auto;transform:translate(-50%,-50%);font-size:${GEO.fb_text_height * ppd}px;line-height:1.2`);
      fbText.className = "fbtext";
      const startBtn = add("div", 0, 0, 2 * MOUSE.start_radius, 2 * MOUSE.start_radius, "border-radius:50%;background:#fff;border:2px solid #222");
      const holdHint = add("div", 0, -2.2, 0, 0, `width:auto;height:auto;transform:translate(-50%,-50%);font-size:${0.7 * ppd}px;line-height:1.2;white-space:nowrap;color:#fff;font-family:Arial,Helvetica,sans-serif`);
      holdHint.textContent = cond.text.hold_hint;
      stage.style.userSelect = "none";                 // holding the button and moving must not select or drag anything

      const ms = sec => sec * 1000 / SPEED;
      const tStudyEnd = Math.max(...T.start) + T.dur;                        // the study routine ends when its last component does
      const maskDur = (C.MASK_VISUAL || C.MASK_AUDIO) ? T.mask_dur : 0;      // :1816
      const tReady = tStudyEnd + maskDur;                                    // the study list (and its mask) is over: the start circle comes on
      const ev = [[0, "fix", () => show(...fix)], [ms(T.fix_dur), "fix_off", () => hide(...fix)]];
      P.forEach((_, q) => {
        const on = T.start[s.time_perm[q]];
        ev.push([ms(on), "item" + s.time_perm[q], () => show(study[q])], [ms(on + T.dur), "", () => hide(study[q])]);
      });
      ev.push([ms(tStudyEnd), "mask", () => show(...masks)], [ms(tStudyEnd + maskDur), "", () => hide(...masks)]);
      // The cue and the response screen are not on this fixed schedule: they wait for the mouse button to be held down on
      // the start circle (startHold / maybeProbe below); then the cue interval runs and the response screen follows it.
      ev.push([ms(tReady), "circle", () => { startHold(); probeDue = true; maybeProbe(); }]);
      ev.sort((a, b) => a[0] - b[0]);

      const sounds = P.map((_, q) => [T.start[s.time_perm[q]], s.item_snd[s.quad_content[q]].file]);
      if (C.MASK_AUDIO) sounds.push([tStudyEnd, s.mask_snd.file]);
      let probeBuf = null, cueBuf = null;                                    // the probe's and the cue's sound: started with their pictures, not scheduled ahead

      let t0 = null, frame = 1000 / 60, last = null, next = 0, timed = true, finished = false, shownAt = 0;
      const log = { late: 0, gap: 0, hidden: document.hidden ? 1 : 0, onsets: {} };
      const onHide = () => { if (document.hidden && timed) log.hidden = 1; };
      document.addEventListener("visibilitychange", onHide);
      function loop(ts) {
        if (finished) return;
        if (last !== null) { const dt = ts - last; if (timed) log.gap = Math.max(log.gap, dt); if (dt > 3 && dt < 40) frame += 0.1 * (dt - frame); }
        last = ts;
        // An event is put on the frame whose picture time (this callback + one frame) first reaches its onset: the rule of
        // the lab's frame loop (`tThisFlip >= onset - frameTolerance`).
        while (next < ev.length && ts + frame >= t0 + ev[next][0] - 1) {
          const [t, name, fn] = ev[next++];
          shownAt = ts + frame - t0;                                           // when what this event draws is on the screen
          if (name) { log.onsets[name] = Math.round((ts + frame - t0) * 10) / 10; log.late = Math.max(log.late, ts + frame - t0 - t); }
          fn();
        }
        requestAnimationFrame(loop);
      }

      // Decode this trial's six sounds first, then start the clock: every onset is relative to the start, so the delay
      // moves the whole trial (the lab mixes its five sounds at the same point, snr_runtime.py:14-17).
      // (The audio clock stands still until the browser has let the page play sound; the first key press did that.)
      Promise.all([AC.state === "running" ? null : AC.resume(), buffer(s.probe_snd.file), s.cue_snd ? buffer(s.cue_snd.file) : null].concat(sounds.map(([, f]) => buffer(f)))).then(([, pb, cb, ...bufs]) => {
        probeBuf = pb; cueBuf = cb;
        const lead = 0.12;                                                   // time for the audio thread to take the schedule
        const a0 = AC.currentTime + lead;
        t0 = performance.now() + lead * 1000;
        bufs.forEach((b, i) => { const src = AC.createBufferSource(); src.buffer = b; src.connect(AC.destination); src.start(a0 + sounds[i][0] / SPEED); });
        requestAnimationFrame(loop);
      }).catch(e => fatal(`A sound could not be decoded (${esc(e && e.message)}).`));

      // ---- the answer, by mouse ----
      // A browser cannot move the pointer. So the participant brings it to the centre and keeps it there: when the mask
      // ends a start circle appears; the left button has to be PRESSED AND HELD on it; the response screen (the probe on
      // the centre, its sound, the four empty frames) appears as soon as it is held, and from that moment the pointer's
      // path is recorded until the left button is pressed on a frame. Because the press comes before the probe, the
      // participant cannot "decide first and then click". Between the press and the response screen is the CUE interval:
      // the button has to stay down on the centre through it. Letting go, or leaving the circle's place, while the cue
      // is on is counted (hold_broken); the response screen comes all the same, hold_ok is 0 and a reminder follows the
      // answer.
      // Positions are kept in pixels from the screen centre, y upwards (px_per_deg is in the data); times in ms from the
      // onset of the response screen. One sample per pointer event the browser reports (all of them: getCoalescedEvents),
      // thinned to at most one per MOUSE.min_interval_ms; a sample at the onset and one at the answer click.
      const deg = (cx, cy) => [(cx - vw / 2) / ppd, (vh / 2 - cy) / ppd];
      const r1 = v => Math.round(v * 10) / 10;
      const onCircle = (cx, cy) => { const p = deg(cx, cy); return Math.hypot(p[0], p[1]) <= MOUSE.start_radius; };
      let deadline = null, scored = false, onset = null, rec = null, onMove = null, onDown = null, onUp = null;
      let probeDue = false, starting = false, cueOn = false, optionsOn = false;
      const hold = { shown: null, down: false, press: null, wait: null, broken: 0, ignored: 0, xy: null, out: false };
      // full screen or zoom lost before the answer: the trial is void (finished, recorded, not given to Psi)
      s.void = "";
      guard.onTrip = why => { if (!scored) { s.void = s.void || why; hold.down = false; } };

      function startHold() {                 // when the mask ends: the start circle, to be pressed and held
        show(startBtn); stage.style.cursor = "default";
        hold.shown = performance.now();
        window.__hold = { phase: s.phase, trial_i: s.trial_i, x: vw / 2, y: vh / 2 };      // test hook
        onDown = e => {
          if (e.button !== 0 || guard.active) return;
          if (optionsOn) { clickOption(e); return; }
          if (e.pointerType !== "mouse" || !onCircle(e.clientX, e.clientY)) { hold.ignored++; return; }
          e.preventDefault();
          hold.down = true; hold.out = false; hold.xy = [e.clientX, e.clientY];
          if (hold.press === null) hold.press = r1(performance.now() - hold.shown);
          maybeProbe();
        };
        onUp = e => {
          if (e.button !== 0 || e.pointerType !== "mouse" || guard.active) return;
          if (hold.down && cueOn && !optionsOn) hold.broken++;                              // let go while the cue is on
          if (optionsOn && !scored && hold.down) {                                          // the drag ends here: where, when, on which frame
            const p = deg(e.clientX, e.clientY);
            const q = P.findIndex(c => Math.abs(p[0] - c[0]) <= MOUSE.hit[0] / 2 && Math.abs(p[1] - c[1]) <= MOUSE.hit[1] / 2);
            rec.sample(e.clientX, e.clientY, e.timeStamp - onset, true);
            rec.releases++;
            if (rec.release === null) rec.release = { t: r1(e.timeStamp - onset), slot: q < 0 ? null : SLOTS[q] };
          }
          hold.down = false;
        };
        onMove = e => {
          if (e.pointerType !== "mouse" || guard.active) return;
          const list = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
          (list.length ? list : [e]).forEach(c => {
            hold.xy = [c.clientX, c.clientY];
            if (optionsOn) { rec.sample(c.clientX, c.clientY, (c.timeStamp || e.timeStamp) - onset, false); return; }
            const wasOut = hold.out;
            hold.out = !onCircle(c.clientX, c.clientY);
            if (!wasOut && hold.out && hold.down && cueOn) hold.broken++;                   // left the circle's place while the cue is on
            if (wasOut && !hold.out) maybeProbe();                                          // dragged back onto the circle with the button down
          });
        };
        document.addEventListener("pointerdown", onDown);
        document.addEventListener("pointerup", onUp);
        document.addEventListener("pointermove", onMove);
      }

      function maybeProbe() {                // the cue interval starts when the circle is on AND the button is held on it
        if (probeDue && !starting && !(hold.down && !hold.out)) {                           // not held on the circle: say what to do after a moment
          if (!hold.hintTimer) hold.hintTimer = setTimeout(() => { if (!starting) show(holdHint); }, MOUSE.hold_hint_after_ms);
        }
        if (starting || !probeDue || !hold.down || hold.out) return;
        starting = true; clearTimeout(hold.hintTimer); hide(holdHint);
        const now = performance.now() - t0;
        hold.wait = r1(Math.max(0, now - ms(tReady)));                                      // the circle came on -> the button was held on it
        ev.push([now, "cue", startCue]);
      }

      // The cue interval (GRTv3_retrocue_EN.py, "the retro-cue"): the start circle goes, the cue's grey shape is on the
      // centre and its noise plays; on a trial without a cue the fixation cross is there instead and nothing plays.
      // The interval is counted from the frame on which the cue is SHOWN (shownAt, set by the frame loop), not from the
      // moment the button was held: the cue is then on for cue_dur, as in the lab's frame loop, and not for up to two
      // frames less.
      function startCue() {
        hide(startBtn); cueOn = true;
        ev.push([shownAt + ms(T.cue_dur), "cue_off", endCue], [shownAt + ms(T.cue_dur + T.cue_gap), "task", startTask]);
        if (cueEl) {
          show(cueEl);
          const src = AC.createBufferSource(); src.buffer = cueBuf; src.connect(AC.destination); src.start(AC.currentTime + 0.02);
        } else show(...fix);
      }
      function endCue() { if (cueEl) hide(cueEl); else hide(...fix); }

      function startTask() {
        cueOn = false; timed = false;
        hide(startBtn); show(probeSq, ...frames);
        const src = AC.createBufferSource(); src.buffer = probeBuf; src.connect(AC.destination); src.start(AC.currentTime + 0.02);   // the probe's sound, once
        optionsOn = true; window.__hold = null;
        onset = performance.now();
        const xy = hold.xy || [vw / 2, vh / 2];
        hold.ok = (hold.down && !hold.out && hold.broken === 0) ? 1 : 0;                    // on the circle with the button down as the response screen starts
        rec = { x: [], y: [], t: [], last: -1e9, p0: deg(xy[0], xy[1]), init: null, outside: 0, lastXY: xy, release: null, releases: 0 };
        rec.sample = (cx, cy, tt, force) => {
          rec.lastXY = [cx, cy];
          if (tt < 0) return;                                                               // an event from before the onset
          if (!force && tt - rec.last < MOUSE.min_interval_ms) return;
          rec.x.push(r1(cx - vw / 2)); rec.y.push(r1(vh / 2 - cy)); rec.t.push(r1(tt)); rec.last = tt;
          const p = deg(cx, cy);
          if (rec.init === null && Math.hypot(p[0] - rec.p0[0], p[1] - rec.p0[1]) > MOUSE.init_dist) rec.init = r1(tt);
        };
        rec.sample(xy[0], xy[1], 0, true);
        // test hook: where the frames are, in page pixels
        window.__task = { phase: s.phase, trial_i: s.trial_i, block_trial: s.block_trial, adapt_x: s.adapt_x, target_item: s.target_item, opt_perm: s.opt_perm.slice(),
                          cue_type: s.cue_type, cued_item: s.cued_item,
                          centre: [vw / 2, vh / 2], slots: P.map(c => [vw / 2 + c[0] * ppd, vh / 2 - c[1] * ppd]) };
        // real seconds even under ?speed=K: a sped-up test run must not turn the automated driver's answers into misses
        deadline = setTimeout(() => { rec.sample(rec.lastXY[0], rec.lastXY[1], T.resp_limit * 1000, true); answered({ slot: null, rt: null }); }, T.resp_limit * 1000);
      }

      // The answer: the button stays down while the pointer is moved onto a frame (a drag), is let go there, and the
      // frame is then clicked once to confirm. The click is the answer; where the button was let go is recorded
      // (mt_release_slot, mt_release_ms). Letting go anywhere else is not an answer and ends nothing: drag_ok = 0, a
      // reminder follows the answer.
      function clickOption(e) {              // a NEW press of the left button while the frames are on (the held one has to be let go first)
        if (e.pointerType !== "mouse") return;
        const p = deg(e.clientX, e.clientY);
        const q = P.findIndex(c => Math.abs(p[0] - c[0]) <= MOUSE.hit[0] / 2 && Math.abs(p[1] - c[1]) <= MOUSE.hit[1] / 2);
        if (q < 0) { rec.outside++; return; }                                               // a click that is on no frame
        rec.sample(e.clientX, e.clientY, e.timeStamp - onset, true);
        answered({ slot: SLOTS[q], rt: e.timeStamp - onset });
      }

      function answered(info) {
        if (scored) return;                  // a click and the limit in the same instant: the first one counts
        scored = true;
        clearTimeout(deadline);
        document.removeEventListener("pointermove", onMove);
        document.removeEventListener("pointerdown", onDown);
        document.removeEventListener("pointerup", onUp);
        stage.style.cursor = "none";
        window.__task = null;
        hide(probeSq);                        // the answer is in: the feedback text takes the centre
        // ---- scoring: GRTv3_ada_EN.py:2443-2473, with the item STUDIED at the chosen corner as the chosen item ----
        const SLOT_ITEM = {}; SLOTS.forEach((nm, q) => { SLOT_ITEM[nm] = s.opt_perm[q]; });
        const chosen_slot = info.slot;
        const pressed_key = chosen_slot === null ? null : "mouse";
        const init_late = MOUSE.init_limit === null ? 0 : ((rec.init === null || rec.init > MOUSE.init_limit * 1000) ? 1 : 0);
        const drag_ok = (hold.ok && rec.release !== null && rec.release.slot !== null) ? 1 : 0;   // held from the circle until the pointer was on a frame
        const chosen_item = chosen_slot === null ? null : SLOT_ITEM[chosen_slot];
        let outcome = chosen_item === null ? "noresp" : chosen_item === s.target_item ? "correct" : chosen_item === s.cued_item ? "intrusion" : "other";
        let is_correct = outcome === "correct";
        const err_rel = (chosen_item === null || outcome === "correct") ? null : (chosen_item ^ s.target_item);
        // ---- calibration: the Psi update, and its own scoring of the calibrated dimension only ----
        // Mouse-practice trials are scored the same way (the colour only) but Psi is not told. A void trial (full screen
        // or zoom lost) keeps what was clicked, counts as neither right nor wrong, and Psi is not told either.
        // Practice and main trials keep the outcome above (correct / intrusion / other / noresp); Psi has finished.
        const prac = s.phase === "practice_mouse", calib = prac || s.phase === "adapt_col" || s.phase === "adapt_snd";
        const colBlock = prac || s.phase === "adapt_col", psi = colBlock ? psiCol : psiSnd;
        let adapt_resp = null, adapt_corr = null;
        if (calib && chosen_item !== null && !s.void) {
          adapt_resp = colBlock ? (chosen_item & 1) : ((chosen_item >> 1) === 0 ? 1 : 0);      // 1 = pink / 1 = [bi]
          if (!prac) psi.update(adapt_resp);
          adapt_corr = adapt_resp === (s.adapt_x > 0 ? 1 : 0) ? 1 : 0;
          outcome = adapt_corr ? "correct" : "other";
          is_correct = !!adapt_corr;
        }
        if (s.void) { outcome = "void"; is_correct = false; }
        if (s.phase === "practice") { practiceRun++; if (outcome === "correct") practiceCorrect++; }
        const lam = (prac || !calib) ? [null, null] : psi.estimateLambda();
        // ---- feedback ----
        // calibration: the four frames stay, every corner whose item is right on the calibrated dimension gets the thick frame;
        // practice: the corner of the probed item gets it; main blocks: no feedback, only a reminder about the mouse if one is due.
        const notes = (init_late ? "\n" + cond.text.fb_init_late : "") + (hold.ok ? "" : "\n" + cond.text.fb_hold)
          + (hold.ok && chosen_slot !== null && !drag_ok ? "\n" + cond.text.fb_drag : "");
        const now = performance.now() - t0;
        if (s.phase !== "main") {
          const ok = !calib ? (it => it === s.target_item) : colBlock ? (it => (it & 1) === (s.target_item & 1)) : (it => (it >> 1) === (s.target_item >> 1));
          if (!s.void) SLOTS.forEach((nm, q) => { if (ok(SLOT_ITEM[nm])) show(fbFrame[q]); });
          fbText.textContent = s.void ? cond.text.fb_void : (is_correct ? cond.text.fb_correct : chosen_item === null ? cond.text.fb_noresp : cond.text.fb_wrong) + "\n" + cond.text.fb_framed + notes;
          show(fbText);
          ev.push([now + ms(T.feedback), "", () => hide(...frames, ...fbFrame, fbText)],
                  [now + ms(T.feedback) + ms(T.feedback_blank), "", finish]);
        } else {
          hide(...frames);
          const txt = s.void ? cond.text.fb_main_void : notes.slice(1);
          if (txt) {
            fbText.textContent = txt; show(fbText);
            ev.push([now + ms(T.main_note), "", () => hide(fbText)], [now + ms(T.main_note) + ms(T.feedback_blank), "", finish]);
          } else ev.push([now, "", finish]);
        }

        const it = (i) => s.item_snd[i];
        const d = s.data = {
          task: "wm", procedure: "retro_cue", phase: s.phase, is_practice: prac || s.phase === "practice", trial_i: s.trial_i, block: s.block, block_trial: s.block_trial,
          // ---- the retro-cue design: kind of trial, the items' shapes and kinds of noise, the cue, the probe's form ----
          cue_type: s.cue_type, item_shape: JSON.stringify(s.item_shape), item_kind: JSON.stringify(s.item_kind),
          cue_shape: s.cue_shape, cue_kind: s.cue_kind, cue_file: s.cue_snd ? s.cue_snd.file : "", cue_seed: s.cue_snd ? String(s.cue_snd.seed) : "",
          cue_dur: T.cue_dur, cue_gap: T.cue_gap,
          cue_dur_measured_ms: (log.onsets.task === undefined || log.onsets.cue === undefined) ? null : Math.round((log.onsets.task - log.onsets.cue) * 10) / 10,
          probe_form: s.probe_form, probe_shape: s.probe_shape, probe_kind: s.probe_kind,
          adapt_x: s.adapt_x, adapt_index: s.k,
          colour_arc_lo: s.colour_arc[0], colour_arc_hi: s.colour_arc[1], colour_hex_lo: s.colour_hex[0], colour_hex_hi: s.colour_hex[1],
          snr_hi: s.snr[0], snr_lo: s.snr[1],
          quad_content: JSON.stringify(s.quad_content), time_perm: JSON.stringify(s.time_perm), target_serial: s.target_serial,
          mask_dur: maskDur, mask_visual: C.MASK_VISUAL, mask_audio: C.MASK_AUDIO, mask_vis_seed: String(s.mask_vis_seed),
          mask_file: s.mask_snd.file, mask_noise_seed: String(s.mask_snd.seed), mask_noise_db: s.mask_snd.db, mask_noise_rms: s.mask_snd.rms, mask_ref_rms: S.mask.ref_rms,
          cue_valid: s.cue_valid, relation: s.relation, relation_name: C.REL_NAME[s.relation], target_item: s.target_item, cued_item: s.cued_item,
          target_quad: s.target_quad, cue_idx: s.cue_idx, cue_color: s.cue_color,
          target_snr: C.SNR_NAMES[C.ITEM_SNR[s.target_item]], cued_snr: s.cued_item === null ? "" : C.SNR_NAMES[C.ITEM_SNR[s.cued_item]],
          probe_file: s.probe_snd.file, probe_db: s.probe_snd.db, probe_seed: String(s.probe_snd.seed),
          opt_perm: JSON.stringify(s.opt_perm), pressed_key, chosen_slot, chosen_item,
          // the same answer in words: the colour and the label of the item studied at the corner that was clicked, and the label of the probe
          chosen_color: chosen_item === null ? null : s.item_hex[chosen_item], chosen_label: chosen_item === null ? null : s.labels[chosen_item], target_label: s.labels[s.target_item],
          outcome, err_rel,
          err_rel_name: err_rel ? C.REL_NAME[err_rel] : "", is_correct, rt: info.rt === null ? null : Math.round(info.rt * 10) / 10,
          resp_limit_s: T.resp_limit,
          // ---- the mouse: raw samples (px from the screen centre, y upwards; ms from the start click) and what the page itself needed ----
          response_mode: "mouse", mt_x: JSON.stringify(rec.x), mt_y: JSON.stringify(rec.y), mt_t: JSON.stringify(rec.t), mt_n: rec.t.length,
          mt_init_ms: rec.init, init_limit_s: MOUSE.init_limit, init_late, mt_clicks_outside: rec.outside,
          drag_ok, mt_release_ms: rec.release === null ? null : rec.release.t, mt_release_slot: rec.release === null ? null : rec.release.slot, mt_releases: rec.releases,
          hold_ok: hold.ok, hold_broken: hold.broken, hold_press_ms: hold.press, hold_wait_ms: hold.wait, hold_ignored: hold.ignored, pointer_type: "mouse",
          adapt_resp, adapt_corr,
          psi_alpha: lam[0], psi_beta: lam[1], psi_next_index: (prac || !calib) ? null : psi.nextIntensityIndex, psi_next_x: (prac || !calib) ? null : psi.nextIntensity,
          psi_ties: (prac || !calib) ? null : psi.nTies,
          px_per_deg: Math.round(ppd * 1000) / 1000, viewport_w: vw, viewport_h: vh, fullscreen: inFs() ? 1 : 0, device_pixel_ratio: window.devicePixelRatio,
          // version 4: void = "" or what was lost during the trial ("fullscreen" / "zoom"); the two counters run over the session
          void: s.void, fs_exits: guard.fs_exits, zoom_events: guard.zoom_events, zoom_seen: Math.round(zoomSeen() * 1000) / 1000,
          // the uploads BEFORE this trial's own: how many arrived, how many failed, how long the last one took, how many rows it carried
          save_ok: saver.ok, save_fail: saver.fail, save_last_ms: saver.last_ms, save_last_rows: saver.last_rows, save_last_error: saver.last_error,
          audio_sample_rate: AC.sampleRate, audio_base_latency: AC.baseLatency === undefined ? "" : AC.baseLatency, audio_output_latency: AC.outputLatency === undefined ? "" : AC.outputLatency,
          onsets_ms: JSON.stringify(log.onsets), late_max_ms: Math.round(log.late * 10) / 10, frame_gap_max_ms: Math.round(log.gap * 10) / 10, hidden_during_trial: log.hidden,
        };
        [0, 1, 2, 3].forEach(i => { d[`item${i}_file`] = it(i).file; d[`item${i}_db`] = it(i).db; d[`item${i}_seed`] = String(it(i).seed); });
        if (FINAL.ready) Object.assign(d, { main_snr_hi: FINAL.snr[0], main_snr_lo: FINAL.snr[1] });
        SLOTS.forEach((nm, q) => { d["study" + nm] = `${s.item_hex[s.quad_content[q]]}|${it(s.quad_content[q]).file}|t=${T.start[s.time_perm[q]]}`; });   // :1660-1663
        // ---- after the last calibration trial: the estimates and the levels the main task would use (:2549-2569) ----
        if (s.phase === "adapt_snd" && s.block_trial === N_SND) {
          const lc = psiCol.estimateLambda(), ls = psiSnd.estimateLambda();
          const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
          const c = GrtPsi.grtIntensities(psiCol, cond.psi.overall_acc, lc).map(v => clip(v, cond.colour.arc_range[0], cond.colour.arc_range[1]));
          const sn = GrtPsi.grtIntensities(psiSnd, cond.psi.overall_acc, ls).map(v => clip(v, -C.SNR_LIM, C.SNR_LIM));
          Object.assign(d, { psi_col_alpha: lc[0], psi_col_beta: lc[1], psi_snd_alpha: ls[0], psi_snd_beta: ls[1],
                             final_colour_arc_lo: c[0], final_colour_arc_hi: c[1], final_snr_hi: sn[1], final_snr_lo: sn[0],   // HI = hi_snr([bi]), LO = lo_snr([pi]) (:2558)
                             snr_token: C.SND_TOKEN, snr_lim: C.SNR_LIM });
          // The levels of the practice and the main blocks. Colours: the lab's table at the two arc lengths. Sounds: the
          // page cannot mix, so each estimate is moved to the NEAREST signed level of the calibration grid, which is pre-mixed.
          const nearest = v => psiSnd.x.reduce((b, x, i) => Math.abs(x - v) < Math.abs(psiSnd.x[b] - v) ? i : b, 0);
          const kh = nearest(sn[1]), kl = nearest(sn[0]);
          Object.assign(FINAL, { ready: true, arc: [c[0], c[1]], hex: [colourFor(c[0]), colourFor(c[1])], k: [kh, kl], snr: [psiSnd.x[kh], psiSnd.x[kl]], snr_exact: [sn[1], sn[0]] });
          Object.assign(d, { main_snr_hi: FINAL.snr[0], main_snr_lo: FINAL.snr[1], main_colour_hex_lo: FINAL.hex[0], main_colour_hex_hi: FINAL.hex[1] });
          window.__final = FINAL;            // test hook
        }
      }

      function finish() {
        finished = true;
        guard.onTrip = null;
        document.removeEventListener("visibilitychange", onHide);
        el.innerHTML = "";
        done(s.data);
      }
    }

    class GrtWmTrial {
      constructor(jsPsych_) { this.jsPsych = jsPsych_; }
      trial(display_element, trial) { runTrial(display_element, prepareTrial(trial.phase, trial.n, trial.block), data => this.jsPsych.finishTrial(data)); }
    }
    GrtWmTrial.info = { name: "grt-wm-trial", parameters: { phase: { type: jsPsychModule.ParameterType.STRING, default: undefined },
                                                           n: { type: jsPsychModule.ParameterType.INT, default: undefined },
                                                           block: { type: jsPsychModule.ParameterType.INT, default: 0 } } };

    // ---- the session ----
    const timeline = [];
    if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "init" });
    if (!SKIP_CHECK) timeline.push({ type: jsPsychPreload, audio: cond.headphone_check.flatMap(t => t.files).map(f => URLS[f]), show_progress_bar: true, max_load_time: 600000,
                                     message: "<p class='center'>Preparing the sounds…</p>" });
    const page = (html, extra) => Object.assign({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: [" "], post_trial_gap: 300 }, extra || {});
    const lab = txt => `<div class='labtext'>${esc(txt)}</div>`;

    // Intro (GRTv3_ada_EN.py:402-408). This first key press lets the browser start the audio clock.
    timeline.push(page(lab(cond.text.welcome), { on_finish: () => { AC.resume().catch(() => {}); } }));

    // ---- the full-screen gate (version 4): nothing goes on until the page is in full screen and no zoom is seen ----
    // The lab window is full screen. Here the participant is asked to reset the zoom (Ctrl+0) and to click a button
    // (full screen needs a click). The reference values the guard compares with are read 400 ms after full screen is
    // reached: the viewport takes a moment to grow.
    timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", data: { task: "fsgate" },
      stimulus: `<div class='labtext'>${esc(cond.text.fs_gate)}</div><p class='center'><button id='fs-go' class='fsbtn'>${esc(cond.text.fs_button)}</button></p>
                 <p class='center' id='fs-msg' style='min-height:2.4em;color:#ffd27a'></p>`,
      on_load: () => {
        const t0 = performance.now(), root = document.documentElement;
        let clicks = 0, done = false, timer = null;
        if (DISP.require_fullscreen && !(root.requestFullscreen || root.webkitRequestFullscreen)) {
          endEarly(`<p class='center'>${esc(cond.text.fs_unsupported)}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); return;
        }
        const pass = () => {
          if (done || (DISP.require_fullscreen && !inFs())) return;
          const m = document.getElementById("fs-msg");
          if (zoomBad()) { if (m) m.textContent = cond.text.zoom_lost.replace(/\n+/g, " "); return; }
          done = true; clearInterval(timer); if (m) m.textContent = "";
          setTimeout(() => {
            armGuard();
            jsPsych.data.addProperties({ fs_gate_ms: Math.round(performance.now() - t0), fs_gate_clicks: clicks, dpr_start: guard.base.dpr,
                                         screen_w: window.screen.width, screen_h: window.screen.height });
            window.__fsgate = null;
            jsPsych.finishTrial({ zoom_seen: Math.round(zoomSeen() * 1000) / 1000 });
          }, 400);
        };
        document.getElementById("fs-go").addEventListener("click", () => { clicks++; askFs().then(pass); });
        timer = setInterval(pass, 300);      // also when full screen was reached another way, or once the zoom has been reset
        const r = document.getElementById("fs-go").getBoundingClientRect();
        window.__fsgate = { x: r.left + r.width / 2, y: r.top + r.height / 2 };      // test hook
      } });

    // ---- two requirements (researcher 2026-12-07), asked and recorded; "no" to either ends the session before any trial ----
    // English as a first language: the sound to be told apart is an English consonant contrast. Wired headphones:
    // wireless ones delay the sound by an amount the page cannot measure or correct.
    const ask = (name, html, sorry) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: `<p class='center'>${html}</p><p class='center'>Press <b>Y</b> for yes or <b>N</b> for no.</p>`,
      choices: ["y", "n"], data: { task: "screen", question: name }, post_trial_gap: 300,
      on_finish: d => { const yes = String(d.response).toLowerCase() === "y"; jsPsych.data.addProperties({ [name]: yes ? 1 : 0 });
                        if (!yes) endEarly(`<p class='center'>${sorry}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); } });
    timeline.push(ask("native_english", cond.text.ask_native, cond.text.sorry_native));
    timeline.push(ask("wired_headphones", cond.text.ask_wired, cond.text.sorry_wired));
    // version 6: night-light filters change the colours after the page has drawn them and no page can see them: asked, recorded
    timeline.push(ask("night_light_off", cond.text.ask_night, cond.text.sorry_night));

    // ---- the mouse (version 3): what the page can check, and what it can only ask ----
    // It CAN check that the pointing device reports itself as a mouse: every event carries pointerType, and "touch" (a
    // finger on a touch screen) or "pen" never passes; a device with no hovering pointer at all is stopped at once.
    // It CANNOT tell a mouse from a laptop trackpad: both report "mouse". So the participant is asked (and stopped on
    // "no"), and then has to make one real click with a "mouse" pointer on a circle before anything else happens.
    const fine = window.matchMedia ? (window.matchMedia("(any-pointer: fine)").matches && window.matchMedia("(any-hover: hover)").matches) : true;
    jsPsych.data.addProperties({ pointer_fine: fine ? 1 : 0 });
    if (!fine) timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", stimulus: "", trial_duration: 10,
                               on_finish: () => endEarly(`<p class='center'>${cond.text.no_pointer}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`) });
    timeline.push(ask("uses_mouse", cond.text.ask_mouse, cond.text.sorry_mouse));
    timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", data: { task: "mousecheck" },
      stimulus: `<p class='center'>${cond.text.mouse_check}</p><p class='center' id='mc-msg' style='min-height:2.4em;color:#ffd27a'></p>
                 <div id='mc-target' style='width:56px;height:56px;border-radius:50%;background:#fff;border:2px solid #222;margin:6vh 0 0 62%;cursor:pointer'></div>`,
      on_load: () => {
        const t0 = performance.now(); let moves = 0, refused = 0;
        const mv = e => { if (e.pointerType === "mouse") moves++; };
        const dn = e => {
          const el = document.getElementById("mc-target"); if (!el) return;
          const r = el.getBoundingClientRect(), hit = Math.hypot(e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height / 2)) <= r.width / 2;
          if (!hit || e.button !== 0) return;
          if (e.pointerType !== "mouse") { refused++; document.getElementById("mc-msg").textContent = cond.text.mouse_check_bad.replace("{type}", e.pointerType || "unknown"); return; }
          document.removeEventListener("pointermove", mv); document.removeEventListener("pointerdown", dn);
          jsPsych.data.addProperties({ mouse_check_ms: Math.round(performance.now() - t0), mouse_check_refused: refused });
          window.__mousecheck = null;
          jsPsych.finishTrial({ moves_before_click: moves });
        };
        document.addEventListener("pointermove", mv); document.addEventListener("pointerdown", dn);
        const r = document.getElementById("mc-target").getBoundingClientRect();
        window.__mousecheck = { x: r.left + r.width / 2, y: r.top + r.height / 2 };      // test hook
      } });

    // ---- headphone screening (Woods et al., 2017), as in online/calib_pilot ----
    if (!SKIP_CHECK) {
      timeline.push(page(`<p>First a short headphone check (${cond.headphone_check.length} trials).</p>
        <p>You will hear three tones. One of them is <b>quieter</b> than the other two. Press <b>1</b>, <b>2</b> or <b>3</b> for the quietest tone.</p>
        <p>Press the space bar to begin.</p>`));
      cond.headphone_check.forEach(t => {
        t.files.forEach((f, i) => {
          timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: URLS[f], choices: "NO_KEYS", trial_ends_after_audio: true,
                          prompt: `<div class='fix'>${i + 1}</div>`, post_trial_gap: 300 });
        });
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

    // instruction_normal: the lab's text with the session's structure reworded and the lab's mouse wording for the answer
    // (the lab shows its picture of the four keys only when it answers with keys; there is none here).
    timeline.push(page(`<div class='labtext instr'>${esc(cond.text.instructions)}</div>`));

    // practice for handling the mouse, then the lab's line that says the first part starts (GRTv3_ada_EN.py:2639-2640)
    for (let n = 0; n < N_PRAC; n++) timeline.push({ type: GrtWmTrial, phase: "practice_mouse", n });
    if (N_PRAC) timeline.push(page(lab(cond.text.practice_done)));
    for (let n = 0; n < N_COL; n++) timeline.push({ type: GrtWmTrial, phase: "adapt_col", n });
    timeline.push(page(lab(cond.text.rest_after_colour)));                    // rest (:2641-2647)
    for (let n = 0; n < N_SND; n++) timeline.push({ type: GrtWmTrial, phase: "adapt_snd", n });
    // ---- the lab program's practice (with the cue and feedback) and its main blocks (with the cue, no feedback) ----
    const fill = (txt, o) => txt.replace(/\{(\w+)\}/g, (m, k) => (k in o ? o[k] : m));
    timeline.push(page(lab(cond.text.rest_after_sound)));
    for (let n = 0; n < N_PRW; n++) timeline.push({ type: GrtWmTrial, phase: "practice", n });
    timeline.push(page(() => lab(fill(cond.text.practice_wm_done, { correct: practiceCorrect, pct: (100 * practiceCorrect / Math.max(cond.practice_wm.n, 1)).toFixed(0) }))));
    for (let b = 0; b < MAIN.blocks; b++) {
      for (let n = 0; n < N_BLOCK; n++) timeline.push({ type: GrtWmTrial, phase: "main", n, block: b });
      if (b < MAIN.blocks - 1) timeline.push(page(lab(fill(cond.text.block_done, { done: b + 1 }))));
    }

    // The last trial's own upload has to be through before the plugin sends the complete file and closes the session.
    if (onPavlovia) timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", stimulus: `<p class='center'>${esc(cond.text.saving)}</p>`,
                                    on_load: () => { saver.current.then(() => jsPsych.finishTrial({ save_ok: saver.ok, save_fail: saver.fail })); } });
    if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "finish", participantId: PID });
    // the data are saved: from here the session counts as completed (a Prolific participant is sent back after this page)
    timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: FROM_PROLIFIC ? 3000 : 1500, on_start: () => { completed = true; },
                    stimulus: "<p class='center'>That is the end of the session. Thank you very much!</p>"
                      + (!FROM_PROLIFIC ? "" : PCODE ? `<p class='center'>You will now be taken back to Prolific. If that does not happen, use this link: <a href="${prolificUrl}" style="color:#cfe6ff">${prolificUrl}</a></p>`
                                                     : "<p class='center'>Your Prolific ID has been recorded. You can close this window and go back to Prolific.</p>") });
    jsPsych.run(timeline);
  }).catch(e => {
    // anything not already reported by fatal(): show it, a blank page tells the participant and the researcher nothing
    if (!String(e && e.message).startsWith("grt_retrocue:")) fatal(`An unexpected error stopped the page: ${esc(e && e.message)}.`);
    throw e;
  });
});
