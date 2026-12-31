# online/CLAUDE.md

The pages that run in a browser (Pavlovia, Prolific). This file loads when you work with
files under `online/`. The root `CLAUDE.md` holds what applies everywhere: the researcher's
standing rules, the loop for a change, the tests table. Paths and commands below are
written from the repository root.

## Checklist: changing an online page

```
1 edit      the SOURCE: online/grt_calib/experiment.js (GRT with a cue), online/grt_nocue/experiment.js
            (GRT without a cue: its own program, not a copy to keep in step), online/grt_retrocue/experiment.js
            (GRT with a retro-cue: its own program too), online/sft_retrocue/ (SFT with a retro-cue), or
            online/sft_calib/ for the two original SFT projects (online/sft_main/ holds copies). Settings and texts that the lab owns
            are read from the lab script by the generator, not typed again.
2 version   raise the plan version in the generator (VERSION in make_grt_calib_stimuli.py,
            version= in make_sft_calib_stimuli.py) when the participant's experience or the
            data columns change; the tests assert the number; the README gets one paragraph
            per version.
3 build     python online/make_grt_calib_stimuli.py     | python online/make_sft_calib_stimuli.py     | python online/make_grt_nocue_stimuli.py
            python online/pack_stimuli.py grt_calib     | ... sft_calib ; ... sft_main                 | ... grt_nocue
            python online/check_pavlovia_deploy.py --pilot <name> --write-manifest   (each folder)
4 driver    a new step the participant has to take (a button, a question) needs the same step
            in online/*_browser_test.js, or every browser test hangs at it.
5 converter new columns go through online/pavlovia_to_*_csv.py; anything the fit must skip
            (void trials) is skipped in the page, the converter's summary, the offline fit
            and analyze/_common.py alike.
6 test      the tests table of the root CLAUDE.md, then one full-length session if the trial loop changed.
7 commit    as in the loop of the root CLAUDE.md.
8 deploy    see below. Say which projects were pushed and what the check printed.
```

## Deploying to Pavlovia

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

## One build, two SFT projects

`online/make_sft_calib_stimuli.py`: ONE build writes the TWO online SFT projects (DECISIONS 42):
online/sft_calib/ = the adaptive procedure only (two calibrations, each
followed by the fit on the page, then the end; Pavlovia LoraC/sft_calib)
and online/sft_main/ = the same, then the main task at the participant's
own H / L (LoraC/sft_main). One page program: experiment.js, index.html
and js/ are edited in sft_calib/ ONLY and copied to sft_main/ by the
build; the two differ only in conditions.json (sft_main has `dfp`).

## Gotchas that have already bitten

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
- **`online/grt_nocue/` shares its build with `grt_calib` but not its page program** (DECISIONS 46).
  `psi.js`, `index.html` and `js/` there are COPIES made by `online/make_grt_nocue_stimuli.py`: edit them in
  `grt_calib/`, then rebuild BOTH projects (a new `psi.js` changes both plans' checksum). `experiment.js` is NOT a
  copy: a fix that both pages need is made twice, by hand. A change to `online/make_grt_calib_stimuli.py` runs for
  both: run `tests/test_grt_calib_plan.py` and `tests/test_grt_nocue_plan.py`.
- **`online/grt_retrocue/` is the third project on that build** (DECISIONS 55; `online/make_grt_retrocue_stimuli.py`,
  then `pack_stimuli.py grt_retrocue` and its manifest). Same rules: copies of `psi.js`, `index.html`, `js/`; its own
  `experiment.js`. Its extra sounds (every level again in pulsing noise, the cue noises) come from the hook
  `EXTRA_SOUNDS` of `make_grt_calib_stimuli.py`, which the two other projects leave unset. A change to the shared
  build, `snr_audio.py` or `snr_runtime.py` changes the checksums in ALL THREE plans: rebuild, repack and rewrite the
  manifest of all three, and run `tests/test_grt_retrocue_plan.py` too. Unlike the other two, this page goes on after
  the calibration (practice, main blocks): a full session is about 110 minutes.
- **`online/sft_retrocue/` is built by ONE command** (DECISIONS 55): `python online/make_sft_retrocue_stimuli.py` writes the
  sounds, the plan, the bundles AND the manifest. `pack_stimuli.py sft_retrocue` refuses. Its `experiment.js` is its own
  source (it started as a copy of `sft_calib`'s; a fix both need is made twice); `index.html` and `js/` are copies from
  `sft_calib/`. The calibration part is `sft_main`'s, file for file: a change to `make_sft_calib_stimuli.py` needs this
  project rebuilt too (`tests/test_sft_retrocue_online.py` fails while they differ). The shapes, noise kinds and cue type
  of every probe are fixed in the plan, one for everybody. Converter: `online/pavlovia_to_sft_retrocue_csv.py`;
  `online/fit_sft_calib.py` does not find its calibration file yet (it reads `<CODE>_simple_calib_trials.csv`).
- **Do not edit `online/sft_main/experiment.js`, `index.html` or `js/`.** They are
  copies; the source is `online/sft_calib/`. After editing there: re-run
  `online/make_sft_calib_stimuli.py`, `pack_stimuli.py` for both folders and both
  manifests (`tests/test_sft_calib_online.py` fails while the copies differ).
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
- **"JS floating point is bad" is not why the online maths is WebAssembly.**
  JS, Python and WebAssembly all use IEEE doubles. The reasons are in
  DECISIONS 41: the same bits in every browser for exp / log, and reusing the
  lab's sampler library. Do not describe it as a precision fix.
