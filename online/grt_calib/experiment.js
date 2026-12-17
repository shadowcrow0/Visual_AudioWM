/* Online GRT calibration (jsPsych 7.3.4): the two adaptive calibration blocks of GRTv3_ada_EN.py and nothing after them.
 * Block 1 calibrates colour (72 trials), block 2 sound (72 trials). Every trial is the full working-memory trial of the
 * lab program: four colour+sound items, one per corner -> mask -> cue -> four options -> the correct option(s) framed.
 * The answer is given with the MOUSE (version 3; versions 1-2 used the keys i / o / k / l): a start circle appears on the
 * screen centre together with the empty frame; the participant presses the left button on it and KEEPS IT PRESSED while
 * the cue item is shown; when the four options appear the pointer is moved onto one of them WITH THE BUTTON STILL DOWN,
 * the button is let go there and the option is clicked once to confirm (within timing.resp_limit seconds; the lab has no
 * limit). The path is recorded from the onset of the options to that click. A browser cannot move
 * the pointer, hence the held start circle; the lab program puts the pointer on the centre itself. Only events whose
 * pointerType is "mouse" are accepted (a touch screen or a pen cannot start a trial); a trackpad reports "mouse" too and
 * cannot be told apart by the page, so the participant is asked. Two Psi procedures (psi.js, a port of AGRT.py) choose each trial's level from the answers so far.
 *
 * Where each rule comes from is cited as GRTv3_ada_EN.py:line. The numbers themselves (durations, sizes, grids, lapse,
 * texts) are NOT written here: online/make_grt_calib_stimuli.py reads them out of the lab program into conditions.json.
 * The sounds are pre-mixed by the lab's mixer; the browser plays files and never mixes.
 *
 * URL parameters:  ?participant=ID   optional; the public link carries none and the page then makes P<date>_<time>
 *                  ?order_seed=N     fixes every random draw of the session (default: drawn at random and logged)
 *                  ?skipcheck=1      no headphone check (the two yes/no questions stay)  (testing only)
 *                  ?maxtrials=N      only N trials per block                         (testing only; logged as test_maxtrials)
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

// ---- self-check: say what is wrong instead of showing an empty page (as in online/calib_pilot/experiment.js) ----
function fatal(what) {
  fatal.shown = true;                    // nothing may draw over this screen: bundles that are still arriving used to put the loading line back
  document.body.innerHTML = `<div class="fatal"><p><b>The session could not start.</b></p><p>${what}</p>
    <p>Nothing has been recorded. Please send this message to the researcher.</p></div>`;
  throw new Error("grt_calib: " + what.replace(/<[^>]+>/g, ""));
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
  const jsPsych = initJsPsych({
    on_finish: () => {
      if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
      if (!onPavlovia) {
        const csv = jsPsych.data.get().csv();
        const pre = document.createElement("pre"); pre.id = "jspsych-data"; pre.textContent = csv; document.body.appendChild(pre);
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `${PID}_grt_calib.csv`;
        a.textContent = "Download the data file"; a.style.cssText = "display:block;color:#cfe6ff;font-size:24px;margin:40px";
        document.body.appendChild(a);
      }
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
        else if (g === "img") URLS[name] = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
        else BYTES[name] = bytes;
      });
      arrived++; tick();
    }))).catch(e => fatal(`This file could not be loaded: ${e.message}.`)).then(() => cond);
  }).then(cond => {
    // every file the plan names must have arrived (a bundle replaced by an older or different one would otherwise only
    // show up as silence in the middle of the session)
    const C = cond.constants, T = cond.timing, GEO = cond.geometry, S = cond.sound, MOUSE = cond.mouse;
    const wantSnd = S.levels.flatMap(lv => lv.hi.concat(lv.lo)).concat(S.fixed.samples, S.mask.samples).map(s => s.file);
    const wantUrl = Object.values(cond.images).concat(SKIP_CHECK ? [] : cond.headphone_check.flatMap(t => t.files));
    const lost = wantSnd.filter(f => !BYTES[f]).concat(wantUrl.filter(f => !URLS[f]));
    if (lost.length) fatal(`${lost.length} of the ${wantSnd.length + wantUrl.length} sounds and pictures are not in the uploaded <code>bundles/</code> files (first one: <code>${lost[0]}</code>).`);

    // ---- the two Psi objects, as AGRTHandler builds them (GRTv3_ada_EN.py:969-972, AGRT.py:307-316) ----
    say("Preparing…");
    let psiCol, psiSnd;
    try {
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

    jsPsych.data.addProperties({ native_english: "", wired_headphones: "", uses_mouse: "", mouse_check_ms: "", mouse_check_refused: "" });
    jsPsych.data.addProperties({ participant: PID, id_source: who.id_source, design: cond.design, version: cond.version, built: cond.built,
                                 order_seed: String(ORDER_SEED), test_maxtrials: MAX_TRIALS === null ? "" : MAX_TRIALS, test_speed: SPEED === 1 ? "" : SPEED,
                                 user_agent: navigator.userAgent });

    // ---- sounds: which pre-mixed sample plays ----
    // The lab mixes a new noise sample for every presentation. Here each signed level has a fixed set (3 samples) and
    // every trial draws from it AT RANDOM, without replacement within the trial: a trial plays at most three sounds of
    // one signed level (two studied items + the cue item), so no two presentations of a trial share a waveform. From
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
    const levelOf = k => S.levels[k >= half ? k - half : half - 1 - k];     // grid point k and its mirror share one magnitude
    const decoded = {};
    const buffer = name => decoded[name] || (decoded[name] = AC.decodeAudioData(BYTES[name].slice().buffer));

    // ---- one trial's content: GRTv3_ada_EN.py:1158-1219 (study), :1806-1814 (cue), :2034-2049 (options) ----
    function prepareTrial(phase, n) {
      const colBlock = phase === "adapt_col";
      const psi = colBlock ? psiCol : psiSnd;
      const k = psi.nextIntensityIndex, x = psi.nextIntensity;
      const s = { phase, block_trial: n + 1, trial_i: (colBlock ? 0 : C.N_ADAPT_COL) + n, target_serial: PLAN[phase][n], k, adapt_x: x };
      drawn = {};
      let cb, sb, study, probePool;
      if (colBlock) {                                                        // :1167-1174
        s.colour_arc = [-Math.abs(x), Math.abs(x)];
        s.colour_hex = [cond.colour.lo_hex[k], cond.colour.hi_hex[k]];
        s.snr = [C.ADAPT_FIX_SNR, C.ADAPT_FIX_SNR];
        cb = x > 0 ? 1 : 0; sb = RNG.int(2);
        study = take("fix", S.fixed.samples, 4); probePool = ["fix", S.fixed.samples];
      } else {                                                               // :1175-1182
        s.snr = [Math.abs(x), -Math.abs(x)];
        s.colour_arc = [C.ADAPT_FIX_ARC, C.ADAPT_FIX_ARC];
        s.colour_hex = [cond.colour.fixed_hex, cond.colour.fixed_hex];
        sb = x > 0 ? 0 : 1; cb = RNG.int(2);
        const lv = levelOf(k);
        study = take(`s${lv.j}hi`, lv.hi, 2).concat(take(`s${lv.j}lo`, lv.lo, 2));     // items 0,1 = high SNR, items 2,3 = low SNR (ITEM_SNR)
        probePool = sb === 0 ? [`s${lv.j}hi`, lv.hi] : [`s${lv.j}lo`, lv.lo];
      }
      s.target_item = cb + 2 * sb;
      s.item_snd = study;                                                    // index = item 0..3
      s.item_hex = [s.colour_hex[0], s.colour_hex[1], s.colour_hex[0], s.colour_hex[1]];
      s.quad_content = RNG.perm(4);                                          // :1204  quadrant (UR, UL, BL, BR) -> item
      s.target_quad = s.quad_content.indexOf(s.target_item);
      s.time_perm = RNG.perm(4);                                             // :1207-1209  quadrant -> serial position, target at target_serial
      const i = s.time_perm.indexOf(s.target_serial);
      [s.time_perm[i], s.time_perm[s.target_quad]] = [s.time_perm[s.target_quad], s.time_perm[i]];
      s.mask_vis_seed = Math.floor(RNG.rnd() * 4294967296) >>> 0;            // :1244 (there: a fresh numpy seed)
      s.mask_snd = take("mask", S.mask.samples, 1)[0];
      s.cue_valid = 1; s.relation = 0;                                       // calibration trials are all valid (:469)
      s.cued_item = s.target_item ^ s.relation;                              // :1806
      s.cue_idx = s.quad_content.indexOf(s.cued_item);
      s.cue_color = s.item_hex[s.target_item];                               // :1813  the cue shows the TARGET's content
      s.probe_snd = take(probePool[0], probePool[1], 1)[0];                  // :1814  a sample of its own, never a studied one
      s.labels = [0, 1, 2, 3].map(it => s.snr[C.ITEM_SNR[it]] > 0 ? C.SND_LABELS[0] : C.SND_LABELS[1]);   // :2035
      s.opt_perm = RNG.perm(4);                                              // :2043  slot (UR, UL, BL, BR) -> item
      return s;
    }

    // ---- one trial on screen: study (:1275-1603) -> mask (:1664-1766) -> cue (:1842-1984) -> task (:2095-2368) -> feedback (:2485-2515) ----
    const SLOTS = GEO.names;                                                 // ['UR', 'UL', 'BL', 'BR'], the order of POS
    function runTrial(el, s, done) {
      const vw = window.innerWidth, vh = window.innerHeight;
      // Degrees -> pixels. The lab's value where the window allows it; otherwise as large as lets the framed options fit.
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
      const study = P.map((p, q) => add("div", p[0], p[1], sq, sq, `background:${s.item_hex[s.quad_content[q]]}`));
      // visual mask: a 32 x 32 texture of uniform grey levels per corner, not interpolated (:944-950, :1246-1248)
      const mrng = makeRng(s.mask_vis_seed);
      const masks = C.MASK_VISUAL ? P.map(p => {
        const c = add("canvas", p[0], p[1], GEO.mask_size, GEO.mask_size); c.width = c.height = GEO.mask_tex_n;
        const ctx = c.getContext("2d"), img = ctx.createImageData(c.width, c.height);
        for (let i = 0; i < c.width * c.height; i++) { const g = Math.round(255 * mrng.rnd()); img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g; img.data[4 * i + 3] = 255; }
        ctx.putImageData(img, 0, 0); return c;
      }) : [];
      const cp = P[s.cue_idx];
      const cueFrame = add("div", cp[0], cp[1], sq, sq, `border:${GEO.cue_frame_line}px solid #fff`);
      const cueItem = add("div", cp[0], cp[1], sq, sq, `background:${s.cue_color}`);
      const box = add("img", 0, 0, GEO.box[0], GEO.box[1]); box.src = URLS[cond.images.box];
      const optLabel = P.map((p, q) => {
        const e = add("div", p[0], p[1] + GEO.gap / 2, GEO.fb_frame[0], GEO.label_height, `font-size:${GEO.label_height * ppd}px;line-height:${GEO.label_height * ppd}px`);
        e.className = "label"; e.textContent = s.labels[s.opt_perm[q]]; return e;
      });
      const optColour = P.map((p, q) => add("div", p[0], p[1] - GEO.gap / 2, sq, sq, `background:${s.item_hex[s.opt_perm[q]]}`));
      const fbFrame = P.map(p => add("div", p[0], p[1], GEO.fb_frame[0], GEO.fb_frame[1], `border:${GEO.fb_frame_line}px solid #fff`));
      const fbText = add("div", 0, 0, 0, 0, `width:auto;height:auto;transform:translate(-50%,-50%);font-size:${GEO.fb_text_height * ppd}px;line-height:1.2`);
      fbText.className = "fbtext";
      const startBtn = add("div", 0, 0, 2 * MOUSE.start_radius, 2 * MOUSE.start_radius, "border-radius:50%;background:#fff;border:2px solid #222");
      const holdHint = add("div", 0, -2.2, 0, 0, `width:auto;height:auto;transform:translate(-50%,-50%);font-size:${0.7 * ppd}px;line-height:1.2;white-space:nowrap;color:#fff;font-family:Arial,Helvetica,sans-serif`);
      holdHint.textContent = cond.text.hold_hint;
      stage.style.userSelect = "none";                 // holding the button and moving must not select or drag anything

      const ms = sec => sec * 1000 / SPEED;
      const tStudyEnd = Math.max(...T.start) + T.dur;                        // the study routine ends when its last component does
      const maskDur = (C.MASK_VISUAL || C.MASK_AUDIO) ? T.mask_dur : 0;      // :1780
      const tCue = tStudyEnd + maskDur, tCueItem = tCue + T.cue_frame, tTask = tCueItem + T.cue_item;
      const ev = [[0, "fix", () => show(...fix)], [ms(T.fix_dur), "fix_off", () => hide(...fix)]];
      P.forEach((_, q) => {
        const on = T.start[s.time_perm[q]];
        ev.push([ms(on), "item" + s.time_perm[q], () => show(study[q])], [ms(on + T.dur), "", () => hide(study[q])]);
      });
      ev.push([ms(tStudyEnd), "mask", () => show(...masks)], [ms(tStudyEnd + maskDur), "", () => hide(...masks)]);
      // The cue item and the options are not on this fixed schedule: the cue item waits for the mouse button to be held
      // down on the start circle (startHold / maybeCue below), and the options follow it by T.cue_item.
      ev.push([ms(tCue), "cue", () => { show(cueFrame); startHold(); }], [ms(tCueItem), "", () => { cueDue = true; maybeCue(); }]);
      ev.sort((a, b) => a[0] - b[0]);

      const sounds = P.map((_, q) => [T.start[s.time_perm[q]], s.item_snd[s.quad_content[q]].file]);
      if (C.MASK_AUDIO) sounds.push([tStudyEnd, s.mask_snd.file]);
      let probeBuf = null;                                                   // the cue item's sound: started when the cue item is, not scheduled ahead

      let t0 = null, frame = 1000 / 60, last = null, next = 0, timed = true, finished = false;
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
          if (name) { log.onsets[name] = Math.round((ts + frame - t0) * 10) / 10; log.late = Math.max(log.late, ts + frame - t0 - t); }
          fn();
        }
        requestAnimationFrame(loop);
      }

      // Decode this trial's six sounds first, then start the clock: every onset is relative to the start, so the delay
      // moves the whole trial (the lab mixes its five sounds at the same point, snr_runtime.py:14-17).
      // (The audio clock stands still until the browser has let the page play sound; the first key press did that.)
      Promise.all([AC.state === "running" ? null : AC.resume(), buffer(s.probe_snd.file)].concat(sounds.map(([, f]) => buffer(f)))).then(([, pb, ...bufs]) => {
        probeBuf = pb;
        const lead = 0.12;                                                   // time for the audio thread to take the schedule
        const a0 = AC.currentTime + lead;
        t0 = performance.now() + lead * 1000;
        bufs.forEach((b, i) => { const src = AC.createBufferSource(); src.buffer = b; src.connect(AC.destination); src.start(a0 + sounds[i][0] / SPEED); });
        requestAnimationFrame(loop);
      }).catch(e => fatal(`A sound could not be decoded (${esc(e && e.message)}).`));

      // ---- the answer, by mouse ----
      // A browser cannot move the pointer. So the participant brings it to the centre and keeps it there: with the empty
      // frame a start circle appears; the left button has to be PRESSED AND HELD on it; the cue item appears only while
      // it is held, the four options follow T.cue_item later, and from that moment the pointer's path is recorded until
      // the left button is pressed on an option. Because the press comes before the cue item, the participant cannot
      // "decide first and then click"; and the options come at a fixed time after the cue item, as in the lab (where the
      // program puts the pointer on the centre). A button let go, or a pointer that leaves the circle, before the options
      // are shown is counted (hold_broken): the trial goes on, is flagged, and a reminder follows the answer.
      // Positions are kept in pixels from the screen centre, y upwards (px_per_deg is in the data); times in ms from the
      // onset of the options. One sample per pointer event the browser reports (all of them: getCoalescedEvents), thinned
      // to at most one per MOUSE.min_interval_ms; a sample at the onset and one at the answer click.
      const deg = (cx, cy) => [(cx - vw / 2) / ppd, (vh / 2 - cy) / ppd];
      const r1 = v => Math.round(v * 10) / 10;
      const onCircle = (cx, cy) => { const p = deg(cx, cy); return Math.hypot(p[0], p[1]) <= MOUSE.start_radius; };
      let deadline = null, scored = false, onset = null, rec = null, onMove = null, onDown = null, onUp = null;
      let cueDue = false, cueOn = false, optionsOn = false;
      const hold = { shown: null, down: false, press: null, wait: null, broken: 0, ignored: 0, xy: null, out: false };

      function startHold() {                 // with the empty frame: the start circle, to be pressed and held
        show(startBtn); stage.style.cursor = "default";
        hold.shown = performance.now();
        window.__hold = { phase: s.phase, trial_i: s.trial_i, x: vw / 2, y: vh / 2 };      // test hook
        onDown = e => {
          if (e.button !== 0) return;
          if (optionsOn) { clickOption(e); return; }
          if (e.pointerType !== "mouse" || !onCircle(e.clientX, e.clientY)) { hold.ignored++; return; }
          e.preventDefault();
          hold.down = true; hold.out = false; hold.xy = [e.clientX, e.clientY];
          if (hold.press === null) hold.press = r1(performance.now() - hold.shown);
          maybeCue();
        };
        onUp = e => {
          if (e.button !== 0 || e.pointerType !== "mouse") return;
          if (hold.down && cueOn && !optionsOn) hold.broken++;                              // let go while the cue item is on
          if (optionsOn && !scored && hold.down) {                                          // the drag ends here: where, when, on which option
            const p = deg(e.clientX, e.clientY);
            const q = P.findIndex(c => Math.abs(p[0] - c[0]) <= MOUSE.hit[0] / 2 && Math.abs(p[1] - c[1]) <= MOUSE.hit[1] / 2);
            rec.sample(e.clientX, e.clientY, e.timeStamp - onset, true);
            rec.releases++;
            if (rec.release === null) rec.release = { t: r1(e.timeStamp - onset), slot: q < 0 ? null : SLOTS[q] };
          }
          hold.down = false;
        };
        onMove = e => {
          if (e.pointerType !== "mouse") return;
          const list = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
          (list.length ? list : [e]).forEach(c => {
            hold.xy = [c.clientX, c.clientY];
            if (optionsOn) { rec.sample(c.clientX, c.clientY, (c.timeStamp || e.timeStamp) - onset, false); return; }
            const outside = !onCircle(c.clientX, c.clientY);
            if (outside && !hold.out && hold.down && cueOn) hold.broken++;                  // left the circle while the cue item is on
            hold.out = outside;
          });
        };
        document.addEventListener("pointerdown", onDown);
        document.addEventListener("pointerup", onUp);
        document.addEventListener("pointermove", onMove);
      }

      function maybeCue() {                  // the cue item starts when it is due AND the button is held on the circle
        if (cueDue && !cueOn && !(hold.down && !hold.out)) {                              // due, but the button is not held on the circle: say what to do after a moment
          if (!hold.hintTimer) hold.hintTimer = setTimeout(() => { if (!cueOn) show(holdHint); }, MOUSE.hold_hint_after_ms);
        }
        if (cueOn || !cueDue || !hold.down || hold.out) return;
        cueOn = true; timed = false; clearTimeout(hold.hintTimer); hide(holdHint);
        const now = performance.now() - t0;
        hold.wait = r1(Math.max(0, now - ms(tCueItem)));                                    // how much later than the schedule (0 = on time)
        const src = AC.createBufferSource(); src.buffer = probeBuf; src.connect(AC.destination); src.start(AC.currentTime + 0.02);
        ev.push([now, "cue_item", () => { hide(cueFrame); show(cueItem); }], [now + ms(T.cue_item), "task", () => { hide(cueItem); startTask(); }]);
      }

      function startTask() {
        hide(startBtn); show(box, ...optLabel, ...optColour);
        optionsOn = true; window.__hold = null;
        onset = performance.now();
        const xy = hold.xy || [vw / 2, vh / 2];
        hold.ok = (hold.down && !hold.out && hold.broken === 0) ? 1 : 0;                    // on the circle, button down, the whole time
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
        // test hook: where the options are, in page pixels
        window.__task = { phase: s.phase, trial_i: s.trial_i, block_trial: s.block_trial, adapt_x: s.adapt_x, target_item: s.target_item, opt_perm: s.opt_perm.slice(),
                          centre: [vw / 2, vh / 2], slots: P.map(c => [vw / 2 + c[0] * ppd, vh / 2 - c[1] * ppd]) };
        // real seconds even under ?speed=K: a sped-up test run must not turn the automated driver's answers into misses
        deadline = setTimeout(() => { rec.sample(rec.lastXY[0], rec.lastXY[1], T.resp_limit * 1000, true); answered({ slot: null, rt: null }); }, T.resp_limit * 1000);
      }

      // The answer: the button stays down while the pointer is moved onto an option (a drag), is let go there, and the
      // option is then clicked once to confirm. The click is the answer; where the button was let go is recorded
      // (mt_release_slot, mt_release_ms). Letting go anywhere else is not an answer and ends nothing: drag_ok = 0, a
      // reminder follows the answer.
      function clickOption(e) {              // a NEW press of the left button while the options are on (the held one has to be let go first)
        if (e.pointerType !== "mouse") return;
        const p = deg(e.clientX, e.clientY);
        const q = P.findIndex(c => Math.abs(p[0] - c[0]) <= MOUSE.hit[0] / 2 && Math.abs(p[1] - c[1]) <= MOUSE.hit[1] / 2);
        if (q < 0) { rec.outside++; return; }                                               // a click that is on no option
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
        hide(box);
        // ---- scoring: GRTv3_ada_EN.py:2379-2409 ----
        const SLOT_ITEM = {}; SLOTS.forEach((nm, q) => { SLOT_ITEM[nm] = s.opt_perm[q]; });
        const chosen_slot = info.slot;
        const pressed_key = chosen_slot === null ? null : "mouse";
        const init_late = MOUSE.init_limit === null ? 0 : ((rec.init === null || rec.init > MOUSE.init_limit * 1000) ? 1 : 0);
        const drag_ok = (hold.ok && rec.release !== null && rec.release.slot !== null) ? 1 : 0;   // held from the circle until the pointer was on an option
        const chosen_item = chosen_slot === null ? null : SLOT_ITEM[chosen_slot];
        let outcome = chosen_item === null ? "noresp" : chosen_item === s.target_item ? "correct" : chosen_item === s.cued_item ? "intrusion" : "other";
        let is_correct = outcome === "correct";
        const err_rel = (chosen_item === null || outcome === "correct") ? null : (chosen_item ^ s.target_item);
        // ---- the Psi update, and the calibration's own scoring of the calibrated dimension only: :2441-2452 ----
        const colBlock = s.phase === "adapt_col", psi = colBlock ? psiCol : psiSnd;
        let adapt_resp = null, adapt_corr = null;
        if (chosen_item !== null) {
          adapt_resp = colBlock ? (chosen_item & 1) : ((chosen_item >> 1) === 0 ? 1 : 0);      // 1 = pink / 1 = [bi]
          psi.update(adapt_resp);
          adapt_corr = adapt_resp === (s.adapt_x > 0 ? 1 : 0) ? 1 : 0;
          outcome = adapt_corr ? "correct" : "other";
          is_correct = !!adapt_corr;
        }
        const lam = psi.estimateLambda();
        // ---- feedback: the options stay, every option that is right on the calibrated dimension is framed: :2485-2515 ----
        const ok = colBlock ? (it => (it & 1) === (s.target_item & 1)) : (it => (it >> 1) === (s.target_item >> 1));
        SLOTS.forEach((nm, q) => { if (ok(SLOT_ITEM[nm])) show(fbFrame[q]); });
        fbText.textContent = (is_correct ? cond.text.fb_correct : chosen_item === null ? cond.text.fb_noresp : cond.text.fb_wrong) + "\n" + cond.text.fb_framed
          + (init_late ? "\n" + cond.text.fb_init_late : "") + (hold.ok ? "" : "\n" + cond.text.fb_hold)
          + (hold.ok && chosen_slot !== null && !drag_ok ? "\n" + cond.text.fb_drag : "");
        show(fbText);
        const now = performance.now() - t0;
        ev.push([now + ms(T.feedback), "", () => hide(...optLabel, ...optColour, ...fbFrame, fbText)],
                [now + ms(T.feedback) + ms(T.feedback_blank), "", finish]);

        const it = (i) => s.item_snd[i];
        const d = s.data = {
          task: "wm", phase: s.phase, is_practice: false, trial_i: s.trial_i, block_trial: s.block_trial,
          adapt_x: s.adapt_x, adapt_index: s.k,
          colour_arc_lo: s.colour_arc[0], colour_arc_hi: s.colour_arc[1], colour_hex_lo: s.colour_hex[0], colour_hex_hi: s.colour_hex[1],
          snr_hi: s.snr[0], snr_lo: s.snr[1],
          quad_content: JSON.stringify(s.quad_content), time_perm: JSON.stringify(s.time_perm), target_serial: s.target_serial,
          mask_dur: maskDur, mask_visual: C.MASK_VISUAL, mask_audio: C.MASK_AUDIO, mask_vis_seed: String(s.mask_vis_seed),
          mask_file: s.mask_snd.file, mask_noise_seed: String(s.mask_snd.seed), mask_noise_db: s.mask_snd.db, mask_noise_rms: s.mask_snd.rms, mask_ref_rms: S.mask.ref_rms,
          cue_valid: s.cue_valid, relation: s.relation, relation_name: C.REL_NAME[s.relation], target_item: s.target_item, cued_item: s.cued_item,
          target_quad: s.target_quad, cue_idx: s.cue_idx, cue_color: s.cue_color,
          target_snr: C.SNR_NAMES[C.ITEM_SNR[s.target_item]], cued_snr: C.SNR_NAMES[C.ITEM_SNR[s.cued_item]],
          probe_file: s.probe_snd.file, probe_db: s.probe_snd.db, probe_seed: String(s.probe_snd.seed),
          opt_perm: JSON.stringify(s.opt_perm), pressed_key, chosen_slot, chosen_item, outcome, err_rel,
          err_rel_name: err_rel ? C.REL_NAME[err_rel] : "", is_correct, rt: info.rt === null ? null : Math.round(info.rt * 10) / 10,
          resp_limit_s: T.resp_limit,
          // ---- the mouse: raw samples (px from the screen centre, y upwards; ms from the start click) and what the page itself needed ----
          response_mode: "mouse", mt_x: JSON.stringify(rec.x), mt_y: JSON.stringify(rec.y), mt_t: JSON.stringify(rec.t), mt_n: rec.t.length,
          mt_init_ms: rec.init, init_limit_s: MOUSE.init_limit, init_late, mt_clicks_outside: rec.outside,
          drag_ok, mt_release_ms: rec.release === null ? null : rec.release.t, mt_release_slot: rec.release === null ? null : rec.release.slot, mt_releases: rec.releases,
          hold_ok: hold.ok, hold_broken: hold.broken, hold_press_ms: hold.press, hold_wait_ms: hold.wait, hold_ignored: hold.ignored, pointer_type: "mouse",
          adapt_resp, adapt_corr,
          psi_alpha: lam[0], psi_beta: lam[1], psi_next_index: psi.nextIntensityIndex, psi_next_x: psi.nextIntensity, psi_ties: psi.nTies,
          px_per_deg: Math.round(ppd * 1000) / 1000, viewport_w: vw, viewport_h: vh, fullscreen: document.fullscreenElement ? 1 : 0, device_pixel_ratio: window.devicePixelRatio,
          audio_sample_rate: AC.sampleRate, audio_base_latency: AC.baseLatency === undefined ? "" : AC.baseLatency, audio_output_latency: AC.outputLatency === undefined ? "" : AC.outputLatency,
          onsets_ms: JSON.stringify(log.onsets), late_max_ms: Math.round(log.late * 10) / 10, frame_gap_max_ms: Math.round(log.gap * 10) / 10, hidden_during_trial: log.hidden,
        };
        [0, 1, 2, 3].forEach(i => { d[`item${i}_file`] = it(i).file; d[`item${i}_db`] = it(i).db; d[`item${i}_seed`] = String(it(i).seed); });
        SLOTS.forEach((nm, q) => { d["study" + nm] = `${s.item_hex[s.quad_content[q]]}|${it(s.quad_content[q]).file}|t=${T.start[s.time_perm[q]]}`; });   // :1624-1627
        // ---- after the last calibration trial: the estimates and the levels the main task would use (:2460-2480) ----
        if (s.phase === "adapt_snd" && s.block_trial === N_SND) {
          const lc = psiCol.estimateLambda(), ls = psiSnd.estimateLambda();
          const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
          const c = GrtPsi.grtIntensities(psiCol, cond.psi.overall_acc, lc).map(v => clip(v, cond.colour.arc_range[0], cond.colour.arc_range[1]));
          const sn = GrtPsi.grtIntensities(psiSnd, cond.psi.overall_acc, ls).map(v => clip(v, -C.SNR_LIM, C.SNR_LIM));
          Object.assign(d, { psi_col_alpha: lc[0], psi_col_beta: lc[1], psi_snd_alpha: ls[0], psi_snd_beta: ls[1],
                             final_colour_arc_lo: c[0], final_colour_arc_hi: c[1], final_snr_hi: sn[1], final_snr_lo: sn[0],   // HI = hi_snr([bi]), LO = lo_snr([pi]) (:2469)
                             snr_token: C.SND_TOKEN, snr_lim: C.SNR_LIM });
        }
      }

      function finish() {
        finished = true;
        document.removeEventListener("visibilitychange", onHide);
        el.innerHTML = "";
        done(s.data);
      }
    }

    class GrtWmTrial {
      constructor(jsPsych_) { this.jsPsych = jsPsych_; }
      trial(display_element, trial) { runTrial(display_element, prepareTrial(trial.phase, trial.n), data => this.jsPsych.finishTrial(data)); }
    }
    GrtWmTrial.info = { name: "grt-wm-trial", parameters: { phase: { type: jsPsychModule.ParameterType.STRING, default: undefined },
                                                           n: { type: jsPsychModule.ParameterType.INT, default: undefined } } };

    // ---- the session ----
    const timeline = [];
    if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "init" });
    if (!SKIP_CHECK) timeline.push({ type: jsPsychPreload, audio: cond.headphone_check.flatMap(t => t.files).map(f => URLS[f]), show_progress_bar: true, max_load_time: 600000,
                                     message: "<p class='center'>Preparing the sounds…</p>" });
    const page = (html, extra) => Object.assign({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: [" "], post_trial_gap: 300 }, extra || {});
    const lab = txt => `<div class='labtext'>${esc(txt)}</div>`;

    // Intro (GRTv3_ada_EN.py:402-408). The lab window is full screen; the page asks for it on this first key press.
    // The same key press lets the browser start the audio clock.
    timeline.push(page(lab(cond.text.welcome), { on_finish: () => { const r = document.documentElement; if (r.requestFullscreen) r.requestFullscreen().catch(() => {}); AC.resume().catch(() => {}); } }));

    // ---- two requirements (researcher 2026-12-07), asked and recorded; "no" to either ends the session before any trial ----
    // English as a first language: the sound to be told apart is an English consonant contrast. Wired headphones:
    // wireless ones delay the sound by an amount the page cannot measure or correct.
    const ask = (name, html, sorry) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: `<p class='center'>${html}</p><p class='center'>Press <b>Y</b> for yes or <b>N</b> for no.</p>`,
      choices: ["y", "n"], data: { task: "screen", question: name }, post_trial_gap: 300,
      on_finish: d => { const yes = String(d.response).toLowerCase() === "y"; jsPsych.data.addProperties({ [name]: yes ? 1 : 0 });
                        if (!yes) jsPsych.endExperiment(`<p class='center'>${sorry}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); } });
    timeline.push(ask("native_english", cond.text.ask_native, cond.text.sorry_native));
    timeline.push(ask("wired_headphones", cond.text.ask_wired, cond.text.sorry_wired));

    // ---- the mouse (version 3): what the page can check, and what it can only ask ----
    // It CAN check that the pointing device reports itself as a mouse: every event carries pointerType, and "touch" (a
    // finger on a touch screen) or "pen" never passes; a device with no hovering pointer at all is stopped at once.
    // It CANNOT tell a mouse from a laptop trackpad: both report "mouse". So the participant is asked (and stopped on
    // "no"), and then has to make one real click with a "mouse" pointer on a circle before anything else happens.
    const fine = window.matchMedia ? (window.matchMedia("(any-pointer: fine)").matches && window.matchMedia("(any-hover: hover)").matches) : true;
    jsPsych.data.addProperties({ pointer_fine: fine ? 1 : 0 });
    if (!fine) timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", stimulus: "", trial_duration: 10,
                               on_finish: () => jsPsych.endExperiment(`<p class='center'>${cond.text.no_pointer}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`) });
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
        on_finish: () => { if (jsPsych.data.get().last(1).values()[0].hp_pass === 0) jsPsych.endExperiment("<p class='center'>Thank you.</p>"); } });
    }

    // instruction_normal: the lab's text with the session's structure reworded and the lab's mouse wording for the answer
    // (the lab shows its picture of the four keys only when it answers with keys; there is none here).
    timeline.push(page(`<div class='labtext instr'>${esc(cond.text.instructions)}</div>`));

    for (let n = 0; n < N_COL; n++) timeline.push({ type: GrtWmTrial, phase: "adapt_col", n });
    timeline.push(page(lab(cond.text.rest_after_colour)));                    // rest (:2538-2544)
    for (let n = 0; n < N_SND; n++) timeline.push({ type: GrtWmTrial, phase: "adapt_snd", n });

    if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "finish" });
    timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: 1500,
                    stimulus: "<p class='center'>That is the end of the session. Thank you very much!</p>" });
    jsPsych.run(timeline);
  }).catch(e => {
    // anything not already reported by fatal(): show it, a blank page tells the participant and the researcher nothing
    if (!String(e && e.message).startsWith("grt_calib:")) fatal(`An unexpected error stopped the page: ${esc(e && e.message)}.`);
    throw e;
  });
});
