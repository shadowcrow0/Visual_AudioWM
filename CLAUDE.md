# CLAUDE.md

## What this repo is

A **PsychoPy** experiment on **audiovisual working memory**, analysed with
**GRT** (General Recognition Theory). The question: when you remember a colour
paired with a speech sound, are the two features stored independently, or does
one interfere with the other?

Each item is a **colour × sound** pair, encoded as 2 bits:

```
item = 0     1     2     3
color  C1    C2    C1    C2      colour = i & 1
sound  S1    S1    S2    S2      sound  = (i >> 1) & 1

so:  target ^ 1 = differs in colour only
     target ^ 2 = differs in sound only
     target ^ 3 = differs in both
```

That XOR trick is used throughout the trial code — `relation` in the data files
is exactly this value.

## Workflow (read this before starting any task)

This section is the order of work. The rest of the file is reference. `ARCHITECTURE.md`
says which file owns which constant; `DECISIONS.md` says why a value is what it is.

### What a request is about

| The request mentions | Files | Runs where |
|---|---|---|
| GRT in the lab | `GRTv3_ada_EN.py`, `mouse_measures.py`, `AGRT.py` | PsychoPy, lab machine only |
| SFT in the lab | `SFT_WM_nochange_EN.py`, `adaptive_vawm_EN.py`, the sibling repo `../adaptiveSFT` | PsychoPy, lab machine only |
| online / Pavlovia / Prolific | `online/` (projects `grt_calib`, `sft_calib`, `sft_main`; the pilots `snr_pilot`, `calib_pilot`) | a browser; headless Chromium here |
| analysis of collected data | `analyze/`, `data/` | here |

"Do the lab version too" is a separate request each time: a change to an online page is not
copied into the lab script, or the other way round, unless the researcher says so.

### The researcher's standing rules

These were given in conversation and hold for every task. They are not open for
re-decision; when one is in the way, say so and stop.

- **Reply in Traditional Chinese, short, answer first.** Plain words, no unexplained jargon.
  Say what was verified and what was only assumed. Text inside figures is English.
- **Participants are private.** Data files live only in this private repository
  (`push_data.py`), never in `VAWM_run` or any public place. Real names, e-mail addresses
  and the name-to-code list are never written into any file, commit, or request to an
  outside service; codes are assigned at conversion (`--id`), and links given to
  participants carry no `?participant=`.
- **No model names** in code, comments, commits, or documents.
- **Do not run real sessions.** Never finish a session or save data through a deployed
  Pavlovia link, never use a link that carries a login token, never run anything against
  a real Prolific account. Testing is local, against stand-ins.
- **Design decisions are the researcher's.** Trial counts, levels, criteria, wording the
  participant reads, what happens to a bad fit, payment rules: do not decide them. Build
  what was asked, keep the lab's existing behaviour for everything not asked, and list the
  open choice (see "Open decisions" below).
- **"Do not test, do as I say" means exactly that**: make the change and report it untested.
- **Passwords and tokens never go through the chat.** Ask with the credential form.
- **Git**: commit on `main`, push, merge `main` into
  `claude/grtv3-ada-adaptivesft-feasibility-btx6w8`, push; the two stay identical. No pull
  request, no `VAWM_run` refresh, unless asked. Nothing is left uncommitted at the end of a turn.

### The loop for any change

```
1 find    grep for the name; read ARCHITECTURE.md §3 for the one file that owns the value,
          and the DECISIONS entry that set it. Do not read the 2800-line scripts whole.
2 change  the one source. For an online page see the checklist below.
3 test    the quick tests in the foreground, the long ones in the background (next table)
4 record  DECISIONS.md: a new numbered entry (decision / why / where / verified / not
          verified). Old entries are dated records: do not rewrite them, add "-> entry N".
          README of the folder; ARCHITECTURE.md if a file or constant moved; a line under
          "Gotchas" here only for something that will bite again.
5 commit  main -> push -> merge into the feature branch -> push
6 report  what changed, what was run and its numbers, what was NOT checked, what the
          researcher has to do, which decisions are open
```

### Tests: what to run and how long it takes

A Python with the packages is not part of the container. Make one outside the repository
(the scratchpad), once per session:

```bash
uv venv --python 3.12 <dir>
uv pip install --python <dir>/bin/python numpy scipy pandas pymc nutpie arviz pytest matplotlib colour-science
# the venv has no pip of its own: always `uv pip install --python <dir>/bin/python ...`
# ../adaptiveSFT must be checked out next to this repository (the fit and its tests import it)
```

| Command | Covers | Time here |
|---|---|---|
| `pytest -q tests/test_sft_calib_online.py tests/test_grt_calib_plan.py tests/test_online_manifest.py` | plans, manifests, converters | 2 s |
| `pytest -q --ignore=tests/test_sft_calib_browser.py --ignore=tests/test_grt_calib_browser.py` | everything without a browser (PyMC fits, WebAssembly rebuild check) | 5 min |
| `pytest -q tests/test_grt_calib_browser.py` | the GRT page in headless Chromium | about 4 min |
| `pytest -q tests/test_sft_calib_browser.py` | both SFT pages in headless Chromium | 8 min |
| `python online/sft_calib_robot.py --out answers.json`, then `node online/sft_calib_browser_test.js out.csv "order_seed=11" answers.json --dir=sft_main` | one full-length simulated SFT session | 25 min |
| `node online/grt_calib_browser_test.js out.csv "order_seed=11"` | one full-length simulated GRT session | 26 min |

- Anything over two minutes runs in the background; write documents meanwhile. Two
  browser runs can go side by side (each driver takes a free port).
- The browser tests need `node` with Playwright (installed here; they skip themselves
  where it is missing). `?maxtrials=N&speed=8&skipcheck=1` makes a session short.
- A full-length session is run once for a change that touches the trial loop, the fit, or
  what is uploaded; its numbers go into the README. Compare the page's fit with an offline
  PyMC fit of the same file (`online/fit_sft_calib.py`).
- A lab script (`GRTv3_ada_EN.py`, `SFT_WM_nochange_EN.py`) can only be compiled here
  (`python -m py_compile`). Say "compiled, not run".
- The WebAssembly modules need Rust with the targets `wasm32-unknown-unknown` and
  `wasm32-wasip1` (`online/build_wasm.py`; `--check` is part of the tests).

### Checklist: changing an online page

```
1 edit      the SOURCE: online/grt_calib/experiment.js, or online/sft_calib/ for both SFT
            projects (online/sft_main/ holds copies). Settings and texts that the lab owns
            are read from the lab script by the generator, not typed again.
2 version   raise the plan version in the generator (VERSION in make_grt_calib_stimuli.py,
            version= in make_sft_calib_stimuli.py) when the participant's experience or the
            data columns change; the tests assert the number; the README gets one paragraph
            per version.
3 build     python online/make_grt_calib_stimuli.py     | python online/make_sft_calib_stimuli.py
            python online/pack_stimuli.py grt_calib     | ... sft_calib ; ... sft_main
            python online/check_pavlovia_deploy.py --pilot <name> --write-manifest   (each folder)
4 driver    a new step the participant has to take (a button, a question) needs the same step
            in online/*_browser_test.js, or every browser test hangs at it.
5 converter new columns go through online/pavlovia_to_*_csv.py; anything the fit must skip
            (void trials) is skipped in the page, the converter's summary, the offline fit
            and analyze/_common.py alike.
6 test      the table above, then one full-length session if the trial loop changed.
7 commit    as in the loop.
8 deploy    see below. Say which projects were pushed and what the check printed.
```

### Deploying to Pavlovia

Pavlovia serves a GitLab project. Git over HTTPS works from here with the saved
credential; its API does not (401), and `lib.pavlovia.org` is not reachable (Pavlovia's
plugin is kept in `tests/fixtures/` for the tests).

```bash
git clone https://gitlab.pavlovia.org/LoraC/<name>.git <scratch>/<name>     # outside this repository
# make its tracked files exactly the files of online/<name>/MANIFEST.sha256, then:
git add -A && git commit -m "Plan version N: ..." && git push https://gitlab.pavlovia.org/LoraC/<name>.git master
sleep 30
python online/check_pavlovia_deploy.py LoraC <name> --pilot <name>         # must end with "N of N files identical."
```

- A new project is made by pushing to a new name. Its run URL answers 404 until the
  researcher sets a status in the Pavlovia dashboard; the check then prints "0 of N".
  That is the researcher's step: report it, do not retry.
- What cannot be seen from here: PILOTING or RUNNING, whether a session saves, credits.
- A Prolific completion code is never invented. Until the researcher gives it the plan has
  none and a finished session is not sent back (`online/PROLIFIC.md`).

### Documents

- Written in Chinese. Every claim about code carries `file:line`, checked against the file
  with `sed -n '<n>p'` after the last edit of that file. Mark each statement: read from the
  code, measured here, or inferred.
- **Editing a cited file moves its line numbers.** Before adding new citations, shift the
  old ones ONCE: map old line -> new line from the equal blocks of
  `difflib.SequenceMatcher(None, <git show HEAD:file>, <working file>)` and rewrite every
  `file:N` in the documents that cite that file. Running it twice shifts twice. Read the
  document into a variable before opening it for writing (`open(p, "w")` empties the file
  at once: two READMEs were lost that way and restored from git).
- Numbers in a document come from a run of this session, with the command that produced
  them reproducible. A figure is made with matplotlib from the real numbers, English
  labels, saved as PNG, sent, and explained panel by panel.
- When a later measurement contradicts an earlier sentence, correct it where it stands with
  a pointer to the new entry. Do not leave both.

### Open decisions

Whatever was built on a default because the researcher has not chosen yet is listed in
`DECISIONS.md` under "還沒決定的", one line each with the entry that explains it, and
repeated at the end of the reply that introduced it. When the researcher decides, strike
the line and add a numbered entry. Do not ask the same question in every reply: once
at the end, in a paragraph of its own.

### While working

- A message that arrives in the middle of a task is answered at once, in a few lines, and
  the task goes on. If it changes the task, say what changes.
- During a long wait, one short line on what is running and how long it still takes.
- Something that fails is diagnosed before it is retried; a test is never made to pass by
  weakening it. If a result looks better or worse than expected, find out why before
  writing it down (the page's H of 18.66 against 18.04 turned out to be sampler noise:
  that became a finding, not a footnote).

## One trial

```
study  ~4.3s   four colour+sound items, one per corner, 1s each
               onsets 0.3 / 1.3 / 2.3 / 3.3s, order reshuffled per trial
               all four items appear every trial (one of each)

cue     2.0s   0-1s  empty white frame at one corner
               1-2s  a colour+sound appears inside that frame
               ⚠ the frame sits where cued_item was studied,
                 but the content shown is target_item

task     ---   four options (colour + label), one per corner, reshuffled
               keys:  i = upper left    o = upper right
                      k = lower left    l = lower right
               GRTv3_ada_EN.py since 2026-12-17 (RESPONSE_MODE = 'mouse', DECISIONS 39, 40):
               a start circle appears on the centre WITH THE EMPTY CUE FRAME; the left
               button is pressed on it and kept down (the cue item waits for that);
               when the options appear the pointer is dragged onto one, the button is
               let go there and the option is clicked once to confirm = the answer.
               The path is recorded every frame (mt_x / mt_y / mt_t) and summarised by
               mouse_measures.py. Same procedure as the online page. 'keys' is kept
               as a fallback switch. GRTv3_EN.py still uses the keys.

rest     ---   only after practice and after each block; skipped otherwise
```

On **valid** trials (2/3 of them) cued_item == target_item, so there is no
conflict. On **invalid** trials the cue points one way and the probe shows
another; picking the cued item is scored `intrusion`.

**Because the probe displays the answer, valid trials are an identification
task, not a memory task.** Memory only enters through the invalid trials'
intrusions. See `review/voicing×顏色互動_資料怎麼量到.md` §1.3 — that wording
matters for any write-up.

Counts: 24 practice + 576 main (4 blocks × 144) = 600 trials, valid:invalid
held at 2:1 within every block. Practice deliberately uses the same ratio.
(`GRTv3_ada_EN.py` differs: 6 mouse-practice trials with `trial_i` −6 … −1, not
given to Psi → 72 + 72 calibration → 15 practice → main; see below.)

## The experiment scripts

**Read `ARCHITECTURE.md` first**: which file owns which constant, what is frozen in
`archive/`, which files to read for which task. Since 2026-11-17 every script
exists once, as the `*_EN.py` file (English console and participant text; the
Chinese-commented twins are frozen in `archive/zh_comments/`).

The GRT scripts are PsychoPy Builder output from `GRTv2.psyexp` (now in
`archive/legacy_vawm_nobox/`), hand-edited afterwards. **Do not regenerate from
Builder** — that would wipe the hand-written sections.

| | `GRTv3_EN.py` | `GRTv3_a.py` (archive) | `GRTv3_ada_EN.py` |
|---|---|---|---|
| Sound stimulus | one token (`snr_audio` key `bi`, natural [bi]), always | same | same |
| Two auditory items | **high SNR** vs **low SNR** (+6 / −6 dB, fixed) | ±SNR from AGRT | ±SNR from AGRT |
| What the listener reports | **the consonant: [bi] or [pi]** | "clear / noisy" | **[bi] or [pi]** |
| Colour axis | fixed ±3.0 ΔE00 | calibrated by a 60-trial AGRT phase | same |
| Calibration | — | 60 joint trials, two f/j questions | **72 colour + 72 sound trials of the real task, then 15 practice with feedback** |
| Status | fixed-level design | superseded by `_ada` | current adaptive design |

**The design (`GRTv3_EN.py`).** One syllable is played all session. Noise masks the
voicing cue, so the low-SNR item is often heard as /pi/. The physical difference
between the two auditory items is the noise level; the *reported* difference is
the consonant.

⚠️ Structural ceiling to state in any write-up: with only /bi/ presented, the
low-SNR item can at best drive responses to **chance** (50/50) — it cannot be
reliably heard as /p/ unless noise produces a systematic b→p bias, which has not
been measured here. So the auditory dimension's d′ is capped and the confusion
matrix is asymmetric. The alternative that avoids this is two tokens (be + pe)
at one shared SNR — which is what `snr_audio.py` was actually built for; it
aligns the two tokens' onsets and voiced-segment RMS so that one SNR number
means the same thing for both.

**`GRTv3_ada_EN.py` — the adaptive design.** Both dimensions are calibrated per
participant by the two independent Psi objects in `AGRT.py` (60 trials, one
audiovisual compound per trial). The sound axis is SNR used as a *stand-in for
the b/p (VOT) continuum*, which the program cannot synthesise: high-SNR /bi/
stands for the b end, low-SNR /bi/ for the p end, 0 dB is the nominal category
boundary, and trial-by-trial feedback anchors the listener's b/p criterion
there. Under that design P(report bi) is meant to run from 1 down to 0 across
SNR, which is exactly the shape `AGRT.py:133` models ([δ/2, 1−δ/2]) — so the
earlier objection (a one-token curve that floors at 0.5 and needs a 1-D
`QuestHandler`) no longer applies. The session runs in three blocks, **all of them the real task** (four
study items → cue → four-corner choice), so the calibrated values reflect the
limit under working-memory load, not bare perception: (1) colour calibration
— Psi proposes a signed distance x, the two colours are ±|x|, and all four
squares play the same clear /bi/ (`ADAPT_FIX_SNR`); the chosen option's colour
bit feeds `_psi1`; (2) sound calibration — Psi proposes s, the two levels are
±|s|, all four squares are the anchor colour (`ADAPT_FIX_ARC` = 0); the chosen
option's syllable bit feeds `_psi2`; (3) the estimates go into the main task,
starting with `N_PRACTICE` (15) practice trials. Calibration trials are all
valid; in them two corners are content-identical (the other dimension does not
vary) and either counts as correct — `outcome`/`is_correct` score only the
calibrated dimension there. Calibration and practice frame the correct
option(s) after each answer; the main blocks give no feedback. Trial counts
per calibration block are `N_ADAPT_COL` / `N_ADAPT_SND` (72 each — half of
Glavan's 144, because each calibration trial here is a full ~8-10 s WM trial
rather than a 2 s judgement; the two blocks take roughly 20-25 minutes).

Two things the code cannot settle: (1) whether low SNR really pushes /bi/
toward /pi/ on this token has **not been piloted** — if it does not, the
estimated sound α/β reflect the learned feedback rule, not perception; and
(2) turning `SND_FEEDBACK` off removes the anchor and the curve may floor at
0.5 again, breaking the model.

⛔ `GRTv3_a.py` asks "clear or noisy" and is kept only as the predecessor (`archive/`).

⚠️ The ±6 dB levels in `GRTv3_EN.py` are **placeholders**, not measured. The low
level needs to be low enough to actually push /bi/ toward /pi/, and that
threshold has not been piloted on this token.

## Supporting modules

```
AGRT.py            Psi adaptive procedure (Kontsevich & Tyler 1999),
                   GRT variant by Glavan 2022. GPL, third-party.
                   Locally patched for a removed scipy API.
                   Two independent Psi objects, one per dimension.

agrt_setup.py      builds the perceptually-uniform colour axis (ΔE00 arc
   +               length, not CIELAB hue angle — hue degrees are not
agrt_colour_lut    perceptually uniform, which would silently break AGRT's
   .json           constant-variance assumption).
                   ⚠ Needs `colour-science`, which PsychoPy's bundled Python
                     does NOT have. So the LUT is generated OFFLINE and the
                     experiment only does a numpy table lookup at runtime.
                     To change the colour gamut, re-run export_lut().

snr_audio.py       mixes speech into speech-shaped noise at an exact SNR.
                   Aligns onset + voiced-segment RMS across tokens, fixes
                   output level so loudness is not a cue, logs the noise
                   seed so any sample can be rebuilt bit-for-bit.

snr_runtime.py     the thin layer between snr_audio and the experiment:
                   mixes a stimulus ON DEMAND at any real dB (~3 ms each),
                   writes a wav, and logs dB + noise seed for every one.
                   Fresh seed per call, so running noise is automatic.
                   `SNRStimulus.rebuild(seed, db)` reconstructs any
                   stimulus that was actually presented.
                   Run `python snr_runtime.py` for its self-check.

audio_device.py    resolves the output device BY NAME, never by index
                   (indices shift between machines and across replugging).

mouse_measures.py  trial measures of one mouse trajectory (numpy only): time to
                   the first movement, pauses on the way, hesitation = both,
                   MAD / AD / AUC against the straight path, direction flips,
                   where the hand first headed. ONE implementation for the lab
                   GRT program and the online converter; thresholds are in its
                   header. DECISIONS 39. Also the lab's per-frame answer logic
                   (HoldTracker: the held start circle; DragAnswer: drag, release,
                   confirming click; measures_to_release), kept here so it can be
                   tested without PsychoPy. DECISIONS 40.

online/build_wasm.py   builds the two WebAssembly modules of the online pages from Rust
                   (DECISIONS 41): online/grt_calib_psi_wasm/ -> the Psi arithmetic, written
                   INTO online/grt_calib/psi.js as base64; online/sft_fit_wasm/ -> the SFT
                   calibration fit (the lab's lnrm model + the nuts-rs sampler under
                   nutpie), sft_fit.wasm. The built modules are committed; --check
                   rebuilds and compares. Since DECISIONS 42 the online SFT page
                   runs the fit after each calibration block.

online/make_sft_calib_stimuli.py   ONE build writes the TWO online SFT projects (DECISIONS 42):
                   online/sft_calib/ = the adaptive procedure only (two calibrations, each
                   followed by the fit on the page, then the end; Pavlovia LoraC/sft_calib)
                   and online/sft_main/ = the same, then the main task at the participant's
                   own H / L (LoraC/sft_main). One page program: experiment.js, index.html
                   and js/ are edited in sft_calib/ ONLY and copied to sft_main/ by the
                   build; the two differ only in conditions.json (sft_main has `dfp`).

push_data.py       run after every session: commits the files of data/ BY NAME
                   and pushes them to the private repository. Refuses any
                   checkout whose origin is not Visual_AudioWM (the run
                   bundle VAWM_run is public). From the bundle it copies
                   into a sparse data-only checkout next to it. Skips
                   folders (*_snr/), robot_* and BROWSERTEST_*. DECISIONS 28.

make_premixed_     writes stimuli/snr3/ and stimuli/snr0/: the 192 SFT tokens pre-mixed at +3 dB and at 0 dB,
  stimuli.py       one fixed noise sample each, with manifest.csv (seed, sha256).
                   For listening and for use outside PsychoPy. The experiment
                   does NOT play them: it still mixes per presentation, so the
                   probe never shares a waveform with the studied item.
                   DECISIONS 29.

sft_noise.py       SFT counterpart of snr_runtime: mixes the consonant
                   tokens into speech-shaped noise at ONE session-wide SNR
                   (`SND_SNR_DB` in SFT_WM_nochange_EN.py, 0.0 dB since
                   2026-12-09, DECISIONS 38; 3.0 dB before; None = clean).
                   Seed per presentation = seed_for(phase, trial, slot):
                   same for every participant, probe ≠ studied item, logged
                   in snd_seed_*, rebuild() is bit-identical. DECISIONS 24.
```

## Gotchas that have already bitten

- **`thisExp.nextEntry()` is written by hand** at the end of the trial loop.
  The loop's handler is built with `isTrials=False`, so PsychoPy does not
  emit it. Without that line all 600 trials overwrite one row and the saved
  file has a single line of data.
- **`GRTv3_EN.py` requires headphones** (`require_headphones=True`) and errors
  out if none are found. Over speakers the delivered SNR is not the
  configured SNR, so the data is worthless.
- **`dim2steps` in `AGRTHandler` sets three grids at once** — the stimulus
  grid, the α grid and the β grid. It is 9 for the b/p continuum because only
  9 audio files exist, which leaves α and β on a 9-point search grid too.
- **The GRT mouse answer has never run under PsychoPy.** It was written and
  compiled in the dev container; its logic is tested without PsychoPy
  (`tests/test_grt_mouse_lab.py`: the classes in `mouse_measures.py`, and the
  cue routine's wait-for-the-held-circle block run from the source with
  stand-ins). Unknown until someone runs it: how `event.Mouse.getPressed`
  behaves on the lab machine, and that `routineTimer.addTime(-wait)` takes the
  wait off the routine clock as the Builder's own non-slip line does.
  `RESPONSE_MODE = 'keys'` restores the key answer (and drops the 6 mouse
  practice trials).
- **`data/<name>_partial.csv` means a session did not end normally.**
  `GRTv3_ada_EN.py` writes every finished trial there after each trial
  (`savePartial`) and deletes it once the complete file is saved.
- **The online GRT page sends data after every trial, under one file name**
  (`..._trials.csv`, replaced each time), then the complete file at the end.
  What Pavlovia's server does with repeated uploads of one name, and how many
  credits a session then costs, has NOT been verified (DECISIONS 40): run one
  short RUNNING session (`?maxtrials=2`) and look before collecting data.
  The online SFT pages do the same since plan version 6 (after every probe; their
  per-trial file holds only the rows that have a `task`), with the same unverified points.
- **Do not hand-edit the lines `WASM_SHA256` / `WASM_B64` of `online/grt_calib/psi.js`.**
  They are the compiled Psi module, written by `online/build_wasm.py`. After
  changing `online/grt_calib_psi_wasm/src/lib.rs`: rebuild, then re-run
  `online/make_grt_calib_stimuli.py` (the plan records the module's checksum and
  the page refuses a psi.js that carries another one), then the manifest.
- **Do not edit `online/sft_main/experiment.js`, `index.html` or `js/`.** They are
  copies; the source is `online/sft_calib/`. After editing there: re-run
  `online/make_sft_calib_stimuli.py`, `pack_stimuli.py` for both folders and both
  manifests (`tests/test_sft_calib_online.py` fails while the copies differ).
- **The SFT colour axis is ΔE76** (straight-line CIELAB distance,
  `adaptive_vawm_EN.py:164`), not ΔE00; a comment said ΔE00 until 2026-12-17. GRT's
  colour axis IS ΔE00 (`agrt_setup.py`). Do not write "ΔE00" for SFT levels.
- **A page cannot detect a night-light filter** (Night Shift, Night light, f.lux):
  the system applies it after the page is drawn. The online pages ASK the
  participant to switch it off (`night_light_off`, self-report). DECISIONS 42.
- **The online pages can be reached from Prolific** (`online/PROLIFIC.md`, DECISIONS 43):
  a link with `PROLIFIC_PID` / `STUDY_ID` / `SESSION_ID` has them recorded and a
  finished, saved session is sent back with the completion code of the plan. The
  codes are EMPTY in the repository (`PROLIFIC_COMPLETION_CODE` in the two
  generators) until the researcher gives them; never invent one. Never run with a
  real Prolific account from here, and nothing here has been checked against
  Prolific itself.
- **Online SFT trials can be `void`** (full screen or zoom lost during the trial,
  plan version 6). The page's fit, `online/fit_sft_calib.py` and
  `analyze/_common.py` all skip them; any new analysis of online files must too.
- **"JS floating point is bad" is not why the online maths is WebAssembly.**
  JS, Python and WebAssembly all use IEEE doubles. The reasons are in
  DECISIONS 41: the same bits in every browser for exp / log, and reusing the
  lab's sampler library. Do not describe it as a precision fix.
- **PsychoPy is not installed in the dev container.** Scripts can be
  `py_compile`d and the pure-numpy modules can be exercised, but nothing
  visual or audio-related can be run here. Say so rather than implying a
  script was executed.

## Open design question

The instructions say *"report which item was there"* but scoring credits the
**probe's** content. On invalid trials a participant following the instructions
literally is recorded as `intrusion`, and there is no trial-by-trial feedback
to teach them otherwise. Relative comparisons across `relation` levels survive
this; absolute rates do not. Fixing it means changing the instruction wording
or the scoring — a design decision for the researcher, not a cleanup.

## `review/`

Chinese-language decision and audit notes: why the auditory dimension went
duration → VOT → SNR, why this consonant pair, statistical plan, what was tried
and abandoned. `決策脈絡_索引.md` is the index.

These are **dated records**. They cite line numbers against the older
`GRTv2.py` / `GRTv2_demo.py` filenames — that is intentional, not staleness to
fix.

## Response style

Replies are in Traditional Chinese (see "The researcher's standing rules").

**Be concise.** Lead with the answer. Cut preamble, restatements of the
question, and closing summaries of what was just said. Length should track the
complexity of the question, not the effort spent on it.

Keep what is load-bearing: caveats that change a decision, what was verified
versus assumed, and the numbers behind a claim. Trim commentary, not evidence.

**Draw figures with Python, not ASCII.** When something has structure (a
timeline, a data flow, a psychometric curve, a before/after, a pipeline), make
a matplotlib figure from the real numbers, save it as PNG, send it, and
explain it panel by panel. Keep ASCII art out of explanations; a markdown
table is fine for a few numbers. Text inside a figure is English (the
researcher's choice). If Chinese is ever needed: the dev container has WenQuanYi
Zen Hei Mono; use ASCII `-` and `b0` / `a2` rather than `−` / subscripts, which
that font lacks.

## Conventions

- `ARCHITECTURE.md` §3 is the single-source table: a constant is defined in
  exactly one file; `SFT_WM_nochange_EN.py` imports its levels and targets from
  `adaptive_vawm_EN.py`.
- `archive/` is frozen: not edited, not bundled, not imported.

- Docs and decision notes are written in Chinese. Code comments may be Chinese
  or English; what matters is one copy per script — never a zh/EN fork.
- Comments explain **why**, especially where a simpler-looking approach was
  tried and failed. Keep that reasoning when editing nearby code.
- Generated per-participant stimuli (`data/*_snr/`, ~130 MB per session) are
  gitignored — they are rebuildable from the dB + seed logged in each trial's
  `snd_*` columns.
