/* Online SFT calibration stage (jsPsych 7.3.4): the colour calibration and the sound calibration of
 * SFT_WM_nochange_EN.py, followed (since plan version 3) by a few sets of its main task, the double-factorial task with
 * the nine colour x sound pairings, at the lab's provisional levels. The plan and every sound are made beforehand by
 * online/make_sft_calib_stimuli.py; the browser shows colours, plays files and records keys. No model is fitted here:
 * online/fit_sft_calib.py does that afterwards with the lab's fit.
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
 * The link carries no participant code: the page makes an id from the date and time, and the researcher gives the
 * code when the file is converted (online/pavlovia_to_sft_calib_csv.py --id CODE).
 *
 * Data, one row per probe (task = "sft_calib"): participant, design, plan_seed, order_seed, snr_db, phase (warmup | calib),
 * dim (colour | audio), trial (position in its phase), row (row of the plan: fixes the files and noise seeds), is_match,
 * x_planned, x, other, answer_same, which, c1, c2, probe_col, snd_s1, snd_s2, probe_snd, seed_s1, seed_s2, seed_probe
 * (STRINGS: a 64-bit integer stored as a JS number is rounded), key, rt (ms from probe onset), correct.
 * Part 3, one row per probe (task = "sft_dfp"), the lab's main-task columns: block (0 = practice), set, probe (position in
 * the set), plan_probe, condition, cond_name (the lab's label: AA, HA, LA, AH, AL, HH, LH, HL, LL), col_level and snd_level
 * (A / H / L: what the probe's colour and sound actually are; the lab's label does not use one letter order throughout),
 * targetCol, targetAud, answer_same, the set's twelve stimuli (color1_target ... audio2_L_file), snd_seed_s1 / _s2 / _probe,
 * key, rt, correct. Rounds follow each other without a page in between, as in the lab. */

const params = new URLSearchParams(window.location.search);
const SKIP_CHECK = params.get("skipcheck") === "1";
const MAX_TRIALS = params.get("maxtrials") ? parseInt(params.get("maxtrials")) : null;
const MAX_SETS = params.get("maxsets") !== null && params.get("maxsets") !== "" ? parseInt(params.get("maxsets")) : null;   // testing: sets of part 3 (0 = no part 3)
const ORDER_SEED = params.get("order_seed") ? (parseInt(params.get("order_seed")) >>> 0) : (Math.floor(Math.random() * 4294967296) >>> 0);
const HP_PASS = 5;
const onPavlovia = typeof jsPsychPavlovia !== "undefined";

function fatal(what) {
  document.body.innerHTML = `<div class="fatal"><p><b>The test could not start.</b></p><p>${what}</p>
    <p>Nothing has been recorded. Please send this message to the researcher.</p></div>`;
  throw new Error("sft_calib: " + what.replace(/<[^>]+>/g, ""));
}
const LIBS = [["js/jspsych.js", typeof initJsPsych], ["js/plugin-html-keyboard-response.js", typeof jsPsychHtmlKeyboardResponse],
              ["js/plugin-audio-keyboard-response.js", typeof jsPsychAudioKeyboardResponse], ["js/plugin-preload.js", typeof jsPsychPreload]];
const BROKEN = LIBS[0][1] === "undefined" ? [LIBS[0][0]] : LIBS.filter(([, t]) => t === "undefined").map(([f]) => f);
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
    display.innerHTML = `<div class="stage"><div class="patch centre" id="probe-patch" style="background:${trial.color}"></div></div>`;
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
  probe_ms: { type: jsPsychModule.ParameterType.INT, default: 1000 }, window_ms: { type: jsPsychModule.ParameterType.INT, default: 3000 } } };

const PID = participantId();
window.__pid = PID;                      // test hook
const jsPsych = initJsPsych({
  on_finish: () => {
    if (!onPavlovia) {
      const csv = jsPsych.data.get().csv();
      const pre = document.createElement("pre"); pre.id = "jspsych-data"; pre.textContent = csv; document.body.appendChild(pre);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `${PID}_sft_calib.csv`;
      a.textContent = "Download the data file"; a.style.cssText = "display:block;color:#9cf;font-size:24px;margin:40px";
      document.body.appendChild(a);
    }
  }
});
window.jsPsychInstance = jsPsych;        // test hook

const SRC = {};
const b64url = (b64) => { const bin = atob(b64); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return URL.createObjectURL(new Blob([u], { type: "audio/wav" })); };
const snd = (name) => SRC[name.replace(/^stim\//, "")] || name;
document.body.innerHTML = "<p style='font-size:22px;margin:40px'>Loading the sounds (about 25 MB)…</p>";

const PARTS = ["p1", "p2", "p3", "p4", "p5", "p6", "d1"];       // online/pack_stimuli.py sft_calib: six parts for the calibration, d1 for part 3
Promise.all([loadJson("conditions.json")].concat((SKIP_CHECK ? [] : ["hp"]).concat(PARTS).map(g => loadJson(`bundles/stim_${g}.json`))))
.catch(e => fatal(`This file could not be loaded: ${e.message}.`))
.then(([cond, ...bundles]) => {
  bundles.forEach(b => Object.entries(b).forEach(([name, b64]) => { SRC[name] = b64url(b64); }));
  const T = cond.timing_ms;
  // which trials of the plan this session runs: all of them, or the first N of each phase when testing
  const pick = (dim, phase) => { const rows = cond.trials.filter(t => t.dim === dim && t.phase === phase); return MAX_TRIALS === null ? rows : rows.slice(0, MAX_TRIALS); };
  const blocks = ["colour", "audio"].map((dim, k) => {
    const warm = pick(dim, "warmup"), cal = pick(dim, "calib");
    // the warm-up keeps the plan's order (match, easiest, match, ...); the calibration trials are shuffled per participant
    return { dim, warm, cal: shuffled(cal.length, (ORDER_SEED + k) >>> 0).map(i => cal[i]) };
  });
  const used = blocks.flatMap(b => b.warm.concat(b.cal));
  // part 3, the double-factorial task: the practice set(s), then the sets without feedback (all of them unless ?maxsets=N)
  const D = cond.dfp;
  const dfpSets = D.sets.filter(st => st.block === 0).slice(0, MAX_SETS === null ? D.n_practice_sets : Math.min(MAX_SETS, D.n_practice_sets))
    .concat(D.sets.filter(st => st.block === 1).slice(0, MAX_SETS === null ? D.n_sets : MAX_SETS));
  const want = used.flatMap(t => [t.file_s1, t.file_s2, t.file_probe]).concat(dfpSets.flatMap(st => [st.file_s1, st.file_s2].concat(st.probes.map(q => q.file))))
    .concat(SKIP_CHECK ? [] : cond.headphone_check.flatMap(t => t.files));
  const lost = want.filter(f => !SRC[f.replace(/^stim\//, "")]);
  if (lost.length) fatal(`${lost.length} of the ${want.length} sounds are not in the uploaded <code>bundles/</code> files (first one: <code>${lost[0]}</code>).`);
  document.body.innerHTML = "";
  window.__hp = cond.headphone_check;    // test hook
  jsPsych.data.addProperties({ native_english: "", wired_headphones: "" });
  jsPsych.data.addProperties({ participant: PID, id_source: "generated", design: cond.design, version: cond.version, plan_seed: cond.plan_seed, order_seed: String(ORDER_SEED),
                               snr_db: cond.snr_db, test_maxtrials: MAX_TRIALS === null ? "" : MAX_TRIALS, test_maxsets: MAX_SETS === null ? "" : MAX_SETS, user_agent: navigator.userAgent });

  const timeline = [];
  if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "init" });
  timeline.push({ type: jsPsychPreload, audio: want.map(snd), show_progress_bar: true, max_load_time: 600000,
                  message: "<p class='center'>Preparing the sounds…</p>" });

  const page = (html) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: [" "], post_trial_gap: 300 });
  const still = (html, ms) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: html, choices: "NO_KEYS", trial_duration: ms });
  const stage = (inner) => `<div class="stage">${inner}</div>`;
  const FIX = stage("<div class='fixmark'>+</div>");
  const nTotal = used.length;

  timeline.push(page(`<p>Welcome. This test takes about 30 minutes. It is for people whose <b>first language is English</b>.</p>
    <p><b>Please use wired headphones</b> (not Bluetooth or other wireless ones, which delay the sound), sit somewhere quiet, and use a computer with a keyboard (not a phone or tablet).</p>
    <p>Set the volume to a comfortable level now (it will not change during the test). Please do not change the screen brightness or switch on a night-light mode during the test.</p>
    <p>Press the space bar to continue.</p>`));

  // Two requirements (researcher 2026-12-07), asked and recorded; "no" to either ends the session before any trial.
  // English as a first language: the sounds to be told apart are English consonants. Wired headphones: wireless ones
  // delay the sound by an amount the page cannot measure, and this stage's model uses response times.
  const ask = (name, html, sorry) => ({ type: jsPsychHtmlKeyboardResponse, stimulus: `<p class='center'>${html}</p><p class='center'>Press <b>Y</b> for yes or <b>N</b> for no.</p>`,
    choices: ["y", "n"], data: { task: "screen", question: name }, post_trial_gap: 300,
    on_finish: d => { const yes = String(d.response).toLowerCase() === "y"; jsPsych.data.addProperties({ [name]: yes ? 1 : 0 });
                      if (!yes) jsPsych.endExperiment(`<p class='center'>${sorry}</p><p class='center'>Nothing has been recorded. Thank you for your interest.</p>`); } });
  timeline.push(ask("native_english", "Is English your first language?", "This study is only for people whose first language is English, so the session ends here."));
  timeline.push(ask("wired_headphones", "Are you wearing wired headphones (connected by a cable, not Bluetooth or wireless)?", "This study needs wired headphones. Please come back to this page when you have a pair."));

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
      on_finish: () => { if (jsPsych.data.get().last(1).values()[0].hp_pass === 0) jsPsych.endExperiment("<p class='center'>Thank you.</p>"); } });
  }

  // ---- one trial ----
  const pushTrial = (t, k, feedback) => {
    const base = { task: "sft_calib", phase: t.phase, dim: t.dim, trial: k + 1, row: t.row, is_match: t.is_match, x_planned: t.x_planned, x: t.x,
                   other: t.other, answer_same: t.answer_same, which: t.which, c1: t.c1, c2: t.c2, probe_col: t.probe_col,
                   snd_s1: t.snd_s1, snd_s2: t.snd_s2, probe_snd: t.probe_snd, seed_s1: String(t.seed_s1), seed_s2: String(t.seed_s2), seed_probe: String(t.seed_probe) };
    timeline.push(still(FIX, T.fix));
    timeline.push(still(stage(`<div class="patch left" style="background:${t.c1}"></div>`), T.colour));
    timeline.push(still(stage(`<div class="patch right" style="background:${t.c2}"></div>`), T.colour));
    [t.file_s1, t.file_s2].forEach(f => timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(f), choices: "NO_KEYS",
                                                        trial_duration: T.sound, prompt: stage("") }));
    timeline.push(still(FIX, T.fix));
    timeline.push({ type: SftProbePlugin, color: t.probe_col, audio: snd(t.file_probe), probe_ms: T.probe, window_ms: T.window, data: base,
                    on_start: () => { window.__probe = { phase: t.phase, dim: t.dim, row: t.row, trial: k + 1, answer_same: t.answer_same, x: t.x, other: t.other }; },   // test hook
                    on_finish: d => { window.__probe = null; d.key = d.response; d.correct = d.response === null ? null : ((d.response === "y") === (d.answer_same === 1) ? 1 : 0); } });
    if (feedback)
      timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: T.feedback,
                      stimulus: () => { const d = jsPsych.data.get().filter({ task: "sft_calib" }).last(1).values()[0];
                                        return stage(`<div class='fixmark small'>${d.response === null ? "No response" : d.correct ? "Correct" : "Wrong"}</div>`); } });
  };

  blocks.forEach((b, bi) => {
    const what = b.dim === "colour" ? "colour" : "sound";
    timeline.push(page(`<p><b>Part ${bi + 1} of 3: ${what}</b> (${b.cal.length} trials after the practice)</p>
      <p>On each trial you will first see two coloured squares and hear two speech sounds in background noise. Try to remember them. Then one colour will appear together with one sound.</p>
      <p><b>Did this colour AND this sound both appear a moment ago?</b></p>
      <p class='center'>Y = yes, both of them did. &nbsp;&nbsp;&nbsp;&nbsp; N = no, at least one of them is different.</p>
      <p>First, ${b.warm.length} practice trials with feedback. Then ${b.cal.length} trials without feedback.</p>
      <p>Please press Y or N on EVERY trial, even when you are not sure. A trial without a response cannot be used.</p>
      <p>Press the space bar to begin.</p>`));
    b.warm.forEach((t, k) => pushTrial(t, k, true));
    timeline.push(page("<p class='center'>Practice done. From now on there is no feedback.</p><p class='center'>Press the space bar to continue.</p>"));
    b.cal.forEach((t, k) => pushTrial(t, k, false));
    if (bi === 0) timeline.push(page("<p class='center'>Part 1 is done. Take a short break if you like.</p><p class='center'>Press the space bar to continue.</p>"));
  });

  // ---- part 3: the double-factorial task (SFT_WM_nochange_EN.py:420 run_sets) ----
  // One round = one study (two colours, two sounds) and then 16 questions about it. The 16 probes cover the nine pairings
  // of colour x sound (A = the studied one, H = clearly different, L = slightly different): AA x4 ("y"), the four with one
  // difference x2 each, the four with two differences x1 each ("n"). The lab shuffles the 16 per set; here the plan's order
  // is shuffled per participant, and `plan_probe` keeps the plan's number (it fixes the file and the noise seed).
  // H and L are the lab's provisional levels, the same for everyone: the lab's own levels come from a fit the page cannot run.
  const lastDfp = () => jsPsych.data.get().filter({ task: "sft_dfp" }).last(1).values()[0];
  const pushSet = (st, si) => {
    const fb = st.block === 0;
    const common = { task: "sft_dfp", block: st.block, set: st.set, snd_seed_s1: String(st.snd_seed_s1), snd_seed_s2: String(st.snd_seed_s2) };
    ["color1_target", "color1_H", "color1_L", "color2_target", "color2_H", "color2_L", "audio1_target_file", "audio1_H_file", "audio1_L_file",
     "audio2_target_file", "audio2_H_file", "audio2_L_file"].forEach(k => { common[k] = st[k]; });
    timeline.push(still(FIX, T.fix));
    timeline.push(still(stage(`<div class="patch left" style="background:${st.color1_target}"></div>`), T.colour));
    timeline.push(still(stage(`<div class="patch right" style="background:${st.color2_target}"></div>`), T.colour));
    [st.file_s1, st.file_s2].forEach(f => timeline.push({ type: jsPsychAudioKeyboardResponse, stimulus: snd(f), choices: "NO_KEYS",
                                                          trial_duration: T.sound, prompt: stage("") }));
    shuffled(st.probes.length, (ORDER_SEED + 100 + si) >>> 0).map(i => st.probes[i]).forEach((q, k) => {
      timeline.push(still(FIX, T.fix));
      timeline.push({ type: SftProbePlugin, color: q.targetCol, audio: snd(q.file), probe_ms: T.probe, window_ms: T.window,
                      data: Object.assign({ probe: k + 1, plan_probe: q.probe, condition: q.condition, cond_name: q.cond_name, col_level: q.col_level, snd_level: q.snd_level, targetCol: q.targetCol,
                                            targetAud: q.targetAud, answer_same: q.answer_same, snd_seed_probe: String(q.snd_seed_probe) }, common),
                      on_start: () => { window.__probe = { phase: "dfp", dim: `b${st.block}s${st.set}`, row: q.probe, trial: k + 1, answer_same: q.answer_same, cond_name: q.cond_name }; },   // test hook
                      on_finish: d => { window.__probe = null; d.key = d.response; d.correct = d.response === null ? null : ((d.response === "y") === (d.answer_same === 1) ? 1 : 0); } });
      if (fb)
        timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: T.feedback,
                        stimulus: () => { const d = lastDfp(); return stage(`<div class='fixmark small'>${d.response === null ? "No response" : d.correct ? "Correct" : "Wrong"}</div>`); } });
    });
  };
  if (dfpSets.length) {
    const nPrac = dfpSets.filter(st => st.block === 0).length, nMain = dfpSets.length - nPrac;
    timeline.push(page(`<p class='center'>Part 2 is done. Take a short break if you like.</p>
      <p><b>Part 3 of 3: the main task</b> (${nPrac ? `${nPrac} practice round${nPrac > 1 ? "s" : ""}, then ` : ""}${nMain} round${nMain === 1 ? "" : "s"})</p>
      <p>Each round starts the same way: two colours and two sounds to remember. Then you will answer ${D.probes_per_set} questions in a row about them, one colour-and-sound pair at a time.</p>
      <p class='center'>Both the same as what you just studied: press Y. &nbsp;&nbsp;&nbsp;&nbsp; Anything different: press N.</p>
      <p>The colours and sounds to remember stay the same for all ${D.probes_per_set} questions of a round, and change with every new round.${nPrac ? " Feedback is shown during practice only." : ""}</p>
      <p>Press the space bar to begin.</p>`));
    dfpSets.forEach((st, si) => {
      if (st.block === 1 && (si === 0 || dfpSets[si - 1].block === 0))
        timeline.push(page(`<p class='center'>${nPrac ? "Practice done. From now on there is no feedback." : "There is no feedback in this part."}</p>
          <p class='center'>Answer as accurately as you can; speed is not important.</p><p class='center'>Press the space bar to continue.</p>`));
      pushSet(st, si);
    });
  }

  if (onPavlovia) timeline.push({ type: jsPsychPavlovia, command: "finish" });
  timeline.push({ type: jsPsychHtmlKeyboardResponse, choices: "NO_KEYS", trial_duration: 1500,
                  stimulus: "<p class='center'>That is the end of the test. Thank you very much!</p>" });
  window.__nTrials = nTotal;             // test hook
  jsPsych.run(timeline);
});
