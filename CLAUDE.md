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
| GRT in the lab | `GRTv3_ada_EN.py` (with a cue), `GRTv3_nocue_EN.py` (no cue, DECISIONS 46), `GRTv3_retrocue_EN.py` (retro-cue, DECISIONS 55), `mouse_measures.py`, `AGRT.py` | PsychoPy, lab machine only |
| SFT in the lab | `SFT_WM_nochange_EN.py`, `SFT_WM_retrocue_EN.py` (retro-cue, DECISIONS 55), `adaptive_vawm_EN.py`, the sibling repo `../adaptiveSFT` | PsychoPy, lab machine only |
| online / Pavlovia / Prolific | `online/` (projects `grt_calib`, `grt_nocue`, `grt_retrocue`, `sft_calib`, `sft_main`, `sft_retrocue`; the pilots `snr_pilot`, `calib_pilot`) | a browser; headless Chromium here |
| analysis of collected data | `analyze/`, `data/` | here |
| practice / 練習 / an exercise number (S10) | `practice/` (`practice/README.md`) | here or the researcher's machine (standard library only) |

GRT exists as THREE programs: the original with a location cue, the no-cue variant (2026-12-24) and the retro-cue
variant (2026-12-31), each with its own lab script and its own online project. SFT exists as TWO: the original and the
retro-cue variant. "Change GRT" or "change SFT" names one of them; a change to one is not copied into the others.

`practice/work/` is the researcher's own practice copy (DECISIONS 50): they are learning by making the edits. When asked for help with
an exercise, explain and hint; do not make the edit or show `practice/_reference/solutions.py` unless they ask for the
answer. Run `python practice/practice.py check <id>` for them, then `page`, when they say an exercise is done.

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
          and the DECISIONS entry that set it. Do not read the long lab scripts whole.
2 change  the one source. For an online page: the checklist in online/CLAUDE.md.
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
uv pip install --python <dir>/bin/python numpy scipy pandas pymc nutpie "arviz<1" numba pytest matplotlib colour-science
# "arviz<1": with arviz 1.x PyMC 5.26 fails at import ("cannot import name 'concat' from 'arviz'") and 15 fit tests fail;
# numba: ../adaptiveSFT imports it (adaptivesft/race.py)
# the venv has no pip of its own: always `uv pip install --python <dir>/bin/python ...`
# ../adaptiveSFT must be checked out next to this repository (the fit and its tests import it)
```

| Command | Covers | Time here |
|---|---|---|
| `pytest -q tests/test_sft_calib_online.py tests/test_grt_calib_plan.py tests/test_online_manifest.py` | plans, manifests, converters | 2 s |
| `pytest -q --ignore=tests/test_sft_calib_browser.py --ignore=tests/test_grt_calib_browser.py --ignore=tests/test_grt_nocue_browser.py --ignore=tests/test_grt_retrocue_browser.py --ignore=tests/test_sft_retrocue_browser.py` | everything without a browser (PyMC fits, WebAssembly rebuild check) | 5 min |
| `pytest -q tests/test_grt_calib_browser.py` | the GRT page in headless Chromium | about 4 min |
| `pytest -q tests/test_grt_nocue_plan.py tests/test_grt_nocue_lab.py tests/test_grt_nocue_browser.py` | the no-cue GRT: plan, lab logic with stand-ins, its page in headless Chromium | 40 s |
| `pytest -q tests/test_grt_retrocue_plan.py tests/test_grt_retrocue_lab.py tests/test_grt_retrocue_browser.py` | the retro-cue GRT: plan and sounds, lab logic with stand-ins, its page in headless Chromium | 80 s |
| `pytest -q tests/test_sft_retrocue_lab.py tests/test_sft_retrocue_online.py tests/test_sft_retrocue_browser.py` | the retro-cue SFT: lab logic with stand-ins, plan and converter, its page in headless Chromium | 8 min (the browser file 7.5 min) |
| `pytest -q tests/test_sft_calib_browser.py` | both SFT pages in headless Chromium | 8 min |
| `python online/sft_calib_robot.py --out answers.json`, then `node online/sft_calib_browser_test.js out.csv "order_seed=11" answers.json --dir=sft_main` | one full-length simulated SFT session | 25 min |
| `node online/grt_calib_browser_test.js out.csv "order_seed=11"` (add `--dir=grt_nocue` for the no-cue page; `--dir=grt_retrocue` runs the whole retro-cue session, about 110 min, never run) | one full-length simulated GRT session | 26 min |

- Anything over two minutes runs in the background; write documents meanwhile. Two
  browser runs can go side by side (each driver takes a free port).
- The browser tests need `node` with Playwright (installed here; they skip themselves
  where it is missing). `?maxtrials=N&speed=8&skipcheck=1` makes a session short.
- A full-length session is run once for a change that touches the trial loop, the fit, or
  what is uploaded; its numbers go into the README. Compare the page's fit with an offline
  PyMC fit of the same file (`online/fit_sft_calib.py`).
- A lab script (`GRTv3_ada_EN.py`, `GRTv3_nocue_EN.py`, `GRTv3_retrocue_EN.py`, `SFT_WM_nochange_EN.py`, `SFT_WM_retrocue_EN.py`) can only be compiled here
  (`python -m py_compile`). Say "compiled, not run".
- The WebAssembly modules need Rust with the targets `wasm32-unknown-unknown` and
  `wasm32-wasip1` (`online/build_wasm.py`; `--check` is part of the tests).

### Online pages

The checklist for changing an online page, the steps for deploying to Pavlovia, and the
gotchas of the online pages are in `online/CLAUDE.md`. It loads when you work with files
under `online/`; read it before any online task. Never invent a Prolific completion code.

### Documents

- Written in Chinese. Every claim about code carries `file:line`, checked against the file
  with `sed -n '<n>p'` after the last edit of that file. Mark each statement: read from the
  code, measured here, or inferred.
- **Editing a cited file moves its line numbers.** Before adding new citations, shift the
  old ones ONCE: map old line -> new line from the equal blocks of
  `difflib.SequenceMatcher(None, <git show HEAD:file>, <working file>)` and rewrite every
  `file:N` in the documents that cite that file. Running it twice shifts twice.
- Numbers in a document come from a run of this session, with the command that produced
  them reproducible. A figure is made with matplotlib from the real numbers, English
  labels, saved as PNG, sent, and explained panel by panel.
- When a later measurement contradicts an earlier sentence, correct it where it stands with
  a pointer to the new entry. Do not leave both.

### Paper text

The paper is written outside this repository. When the researcher pastes a TODO block or a draft paragraph from it,
that is a request for the finished replacement text: English, paper-ready, every number taken from the current
program (not from the old text), with `file:line` for each. Do not answer with comments on the block. If it is not
clear which version is meant (lab or online; GRT with or without a cue), ask once, then write. The skill `procedure`
has the steps and saves the result under `review/paper/generated/`.

### Deliverables

A figure, a text or any other file made for the researcher is sent with the file tool when it is made, and the reply
ends with its full path. A path inside a sentence was not enough: the first procedure figure could not be found until
it was sent again. The skill `wrap-up` lists all of a session's files with what was run and what is left.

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
- If a result looks better or worse than expected, find out why before writing it down
  (the page's H of 18.66 against 18.04 turned out to be sampler noise: that became a
  finding, not a footnote).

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
participant by the two independent Psi objects in `AGRT.py`, one block each
(trial counts below). The sound axis is SNR used as a *stand-in for
the b/p (VOT) continuum*, which the program cannot synthesise: high-SNR /bi/
stands for the b end, low-SNR /bi/ for the p end, 0 dB is the nominal category
boundary, and trial-by-trial feedback anchors the listener's b/p criterion
there. Under that design P(report bi) is meant to run from 1 down to 0 across
SNR, which is exactly the shape `AGRT.py:133` models ([δ/2, 1−δ/2]). The session runs in three blocks, **all of them the real task** (four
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

**`GRTv3_nocue_EN.py` — the same design without a cue** (2026-12-24, DECISIONS 46; a separate program, made from
`GRTv3_ada_EN.py`). After study and mask a start circle appears; once the left button is held on it the response
screen comes at once: the probe (target_item's colour as a square on the screen centre, its sound once) with four EMPTY
frames at the study positions. The participant drags to the corner WHERE THAT ITEM APPEARED and clicks the frame. The
answer is a place; `opt_perm` is `quad_content` there, so the item studied at the chosen corner is scored by the
original's code. No invalid trials: main = 36 per item x serial cell (576). The cue columns are kept with the values of
a valid trial and `procedure = 'no_cue'` tells the files apart: `cue_valid = 1` does NOT mean a cue was shown there.

**The retro-cue programs** (2026-12-31, DECISIONS 54, 55): `GRTv3_retrocue_EN.py` (made from the no-cue program) and
`SFT_WM_retrocue_EN.py` (made from `SFT_WM_nochange_EN.py`). Every studied item has a shape (square / circle) and a kind
of noise (steady / pulsing, `snr_audio.NOISE_KINDS`: one spectrum, one level, the pulsing kind's loudness goes up and
down 16 times a second). Before the test a 1 s cue interval shows a grey shape with the noise alone (no syllable, no
colour): valid = it fits the tested item, invalid = another studied item, none = a fixation cross; mixed 2 : 1 : 1. GRT:
the answer is still the corner where the probe was studied; calibration and mouse practice have no cue and a neutral
probe; main = 18 valid / 9 invalid / 9 none per item x serial cell (576). SFT: the cue interval comes before each of the
16 probes; the cue type is dealt per probe condition. `PROBE_FORM` ('as_studied' / 'neutral') says how the probe is
drawn. `procedure = 'retro_cue'` in the data. Introduction for the researcher: `review/paper/retrocue_programs/`.
⚠ Open and stated in every write-up: with a place as the answer, a valid GRT trial can be answered from the cue alone.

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
  grid, the α grid and the β grid. `GRTv3_ada_EN.py:997` passes 100 for both
  dimensions; a smaller number would coarsen the α and β search too.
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
- **The SFT colour axis is ΔE76** (straight-line CIELAB distance,
  `adaptive_vawm_EN.py:164`), not ΔE00; a comment said ΔE00 until 2026-12-17. GRT's
  colour axis IS ΔE00 (`agrt_setup.py`). Do not write "ΔE00" for SFT levels.
- **Online SFT trials can be `void`** (full screen or zoom lost during the trial,
  plan version 6). The page's fit, `online/fit_sft_calib.py` and
  `analyze/_common.py` all skip them; any new analysis of online files must too.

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
