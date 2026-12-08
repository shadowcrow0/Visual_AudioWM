# Running both experiments on a Mac from the terminal (GRT + SFT)

For a macOS machine where you work in the terminal (vim, no Builder GUI). Covers the SFT experiment
(`SFT_WM_nochange_EN.py` + `sound_perception_EN.py`) and the GRT experiment (`GRTv3_ada_EN.py`, or the
`modular` branch's `GRTv3_ada_modular.py`).

Updated 2026-11-26. **Not executed on a Mac by the author.** What was checked from a Linux container:

- the install line in §1 resolves on macOS for Apple Silicon and Intel, on Python 3.10, 3.11 and 3.12, and every
  package it needs has a macOS wheel (nothing is compiled);
- the same install, the diagnostics and a simulated session were run on Linux with Python 3.12 and 3.10
  (`RUN_ON_LINUX.md`, first table at the top);
- §0 on Linux, 2026-11-26 (`RUN_ON_LINUX.md`, second table at the top): the route-1 `git clone` and `git pull`, the
  `curl` + `unzip` + `mv` lines, the check command, and `debug_adaptivesft_EN.py` inside the fresh clone were run
  (the clone showed `2026-11-24` and `SND_SNR_DB = None`). Route 2's folder layout was tested on clones of local
  copies of the two repositories, not from GitHub.

Not tested at all: every command of this file on macOS itself, the GitHub login of route 2 (§0), permissions (§2),
CoreAudio device names (§3), the window, the keyboard and timing. Report what breaks, with the exact line.

```
 VAWM_run/                         (from §0: the public bundle, or the two source repositories side by side)
    Visual_AudioWM/     SFT_WM_nochange_EN.py  sound_perception_EN.py  adaptive_vawm_EN.py  sft_noise.py
                        debug_adaptivesft_EN.py  GRTv3_ada_EN.py  AGRT.py  snr_audio.py  snr_runtime.py
                        agrt_colour_lut.json  audio_pick.py  stimuli/  data/
    adaptiveSFT/        the PyMC race-model package the SFT calibration imports
```

## 0. Get the code

Two routes. Both end inside a folder `VAWM_run/` that holds `Visual_AudioWM/` and `adaptiveSFT/` side by side, which
is what every later step assumes (a block that starts with `cd Visual_AudioWM` is written from `VAWM_run/`).

| | route 1: the public run bundle | route 2: the two source repositories |
|---|---|---|
| repository | `shadowcrow0/VAWM_run` | `shadowcrow0/Visual_AudioWM` (private) and `shadowcrow0/adaptiveSFT` |
| GitHub login | none | an account with access to Visual_AudioWM |
| code you get | whatever was last bundled, so it can be behind the source | always current |
| what is in it | the run files only: scripts, `stimuli/`, an empty `data/`, these guides, the Windows `.bat` files | everything, also `tests/`, `DECISIONS.md` and the `modular` branch |
| meant for | an experiment machine | development, or when the bundle is behind |

git: `git --version`. If macOS offers to install the command line developer tools, accept; or `brew install git`.
Route 1 without git needs nothing extra, `curl` and `unzip` ship with macOS.

**Route 1 with git**

```bash
git clone https://github.com/shadowcrow0/VAWM_run.git
cd VAWM_run
```

Later updates: `git pull` in `VAWM_run/`. The bundle's `.gitignore` excludes `Visual_AudioWM/data/*` and
`Visual_AudioWM/audio_device.txt`, so a pull leaves the collected data and the pinned device alone.

**Route 1 without git**

```bash
curl -L -o VAWM_run.zip https://github.com/shadowcrow0/VAWM_run/archive/refs/heads/main.zip
unzip -q VAWM_run.zip
mv VAWM_run-main VAWM_run          # the zip unpacks as VAWM_run-main
cd VAWM_run
```

To update later, unpack a new zip into a fresh folder and copy `Visual_AudioWM/data/` and
`Visual_AudioWM/audio_device.txt` across.

**Route 2** (git and a GitHub login)

```bash
mkdir VAWM_run && cd VAWM_run
git clone https://github.com/shadowcrow0/Visual_AudioWM.git
git clone https://github.com/shadowcrow0/adaptiveSFT.git
```

The same with SSH: `git clone git@github.com:shadowcrow0/Visual_AudioWM.git` and
`git clone git@github.com:shadowcrow0/adaptiveSFT.git`. Over HTTPS git asks for your GitHub user name and a personal
access token (not the account password); over SSH the key must be registered with your account. The inner folder
names must stay as they are: the scripts look for a sibling called exactly `adaptiveSFT`
(`adaptive_vawm_EN.py:61`). The outer folder may have any name. Later updates, from `VAWM_run/`:

```bash
git -C Visual_AudioWM pull         # default branch: main
git -C adaptiveSFT pull            # default branch: master
```

**Check what you got** (from `VAWM_run/`)

```bash
git log -1 --format=%ad --date=short                           # route 1 with git: date of the bundle commit
unzip -z ../VAWM_run.zip | tail -1                             # route 1 from the zip: the commit hash (a zip carries no date)
git -C Visual_AudioWM log -1 --format=%ad --date=short         # route 2: date of the source commit
grep -n "^SND_SNR_DB" Visual_AudioWM/SFT_WM_nochange_EN.py     # every route
```

Expect the last line to print `51:SND_SNR_DB = 0.0` (and the comment that follows it in the file). If it prints
`SND_SNR_DB = None`, the bundle predates 2026-11-26, the day the session SNR was set: the experiment would play
every sound without noise, and the guides inside the bundle are the older ones. Ask for the bundle to be refreshed
(`make_run_bundle.py:4`, run in the source repository) and get it again, or use route 2. On 2026-11-26 a fresh
route-1 clone showed `2026-11-24` and `None`; the bundle was refreshed later the same day
(commit `67a437f`) and has shown `3.0` since. The value shows up a second time in §4, in group `[8]` of
`debug_adaptivesft_EN.py`.

Participant data in `Visual_AudioWM/data/` never go into the public VAWM_run repository; `python push_data.py` sends
them to the private Visual_AudioWM repository after every session, from either route (§6b).

## 1. Install (once per Mac, about 10 min, needs internet)

```bash
brew install uv git            # no Homebrew:  curl -LsSf https://astral.sh/uv/install.sh | sh   (then open a new terminal)
cd VAWM_run                    # the folder from §0; skip this line if you are in it already
uv venv --python 3.12 ~/venv-vawm
source ~/venv-vawm/bin/activate

uv pip install psychopy psychtoolbox pytest             # both experiments
uv pip install "pymc>=5.20" nutpie arviz numba          # SFT calibration only; skip on a GRT-only machine
uv pip install --no-deps -e ./adaptiveSFT               # SFT only

python -c "import sys, psychopy, pymc, nutpie, adaptivesft; print('OK python', sys.version.split()[0], 'psychopy', psychopy.__version__, 'pymc', pymc.__version__, 'nutpie', nutpie.__version__)"
```

Expected last line: `OK python 3.12.x psychopy 2026.2.5 pymc 6.4.0 nutpie 0.16.11` (or newer). Every new terminal
needs `source ~/venv-vawm/bin/activate` again.

- **Python version.** PsychoPy 2026.2 declares support for 3.10, 3.11 and 3.12 only. Always pass `--python 3.12`:
  uv does not stop you from using 3.13 or newer (it ignores the upper bound), and that combination is unsupported.
- **wxPython is no longer needed**; PsychoPy now uses PyQt6, installed by the line above.
- Which Python gives which fitting stack:

  | Python | PyMC | nutpie | ArviZ |
  |---|---|---|---|
  | 3.12 | 6.4.0 | 0.16.11 | 1.3.0 |
  | 3.11 | 5.28.5 | 0.16.8 | 0.23.4 |
  | 3.10 | 5.25.1 | 0.15.2 | 0.23.4 |

  Write the versions from the `OK` line into the lab log.
- If `import sounddevice` reports `PortAudio library not found`: `brew install portaudio`.
- If `psychtoolbox` cannot be imported, the scripts still run: PsychoPy falls back from the `ptb` audio backend to
  `sounddevice` with a warning, at the cost of roughly 5–10 ms audio-onset jitter. Note it in the lab log.

## 2. macOS permissions (once per Mac)

| what | where | why |
|---|---|---|
| Input Monitoring for Terminal / iTerm | System Settings → Privacy & Security → Input Monitoring | PsychoPy's PTB keyboard reads raw key events; without it the response keys and `space` are never seen and every trial times out |
| Accessibility for Terminal / iTerm | same pane → Accessibility | fullscreen window focus; otherwise the window may open behind the terminal |
| Do Not Disturb / Focus on | Control Centre | notifications steal the fullscreen window |
| Display sleep off, "Automatically adjust brightness" off, True Tone and Night Shift off | System Settings → Displays | long sessions; colour calibration assumes a constant display |
| Sound: output = headphones, volume fixed at 65 dB | Control Centre → Sound | set it once with a sound level meter while `python audio_pick.py --level` plays (step below), write the number down, do not touch it afterwards |

Grant the permissions **before** the first run; macOS asks only the first time and a denied prompt is hard to find
again.

## 3. Audio device (every new Mac, every new headphone)

```bash
cd Visual_AudioWM
python audio_pick.py                               # table of CoreAudio outputs, and the one that would be chosen
python audio_pick.py --probe --beep                # also open each device, then play a 1 s tone on the chosen one
python audio_pick.py --level                       # 60 s of steady noise at the stimuli's level: hold a sound level meter (A-weighting, slow)
                                                   # against the headphone cushion and move the system volume until it reads 65 dB (decided 2026-12-08)
python audio_pick.py --set "External Headphones"   # pin by (part of) the name -> audio_device.txt
```

Typical CoreAudio names: `MacBook Pro Speakers`, `External Headphones` (3.5 mm jack), `USB Audio Device`, the
headset's brand, AirPods.

- The automatic choice looks for a name containing `headphone`, `headset`, `earphone`, `earbud`, `airpods` or `buds`
  (`audio_pick.py:42`). `External Headphones` matches; `USB Audio Device` and a brand-only name do **not**.
- A device you name yourself is trusted as it is (`audio_pick.py:203`): pin it with `--set`, or pass
  `--audio-device "NAME"`. `--require-headphones` and the GRT script's built-in headphone requirement then pass.
- Do not use Bluetooth (AirPods included): latency is unstable and the codec changes the noise spectrum.

The device name goes into every data row (`audio_device`).

## 4. Check the chain (every new Mac)

```bash
cd Visual_AudioWM
python debug_adaptivesft_EN.py      # SFT: nine groups [0]-[8]; packages, adaptiveSFT found, simulated calibration, a short PyMC fit, audio device, noise mixer
python snr_runtime.py               # GRT: mixes a few stimuli at exact SNRs and verifies the realised SNR (~1 s)
python -m pytest -q tests           # 45 tests, under a minute; route 2 only, the bundle has no tests/
```

Every line of the first one should start with `✔`; a `✘` line prints the fix. It ends with
`DEBUG finished: 0 problem(s).` Group `[8]` must show `SND_SNR_DB = 0.0 (every sound mixed at that SNR)`. That line
gets a `✔` whatever the value is (`debug_adaptivesft_EN.py:364`), so read it: `SND_SNR_DB = None (clean tokens)`
means an old bundle (§0).

## 5. SFT experiment (per participant)

```bash
cd Visual_AudioWM
python SFT_WM_nochange_EN.py --robot --quick           # self-test with a simulated participant, no window, under a minute

# ~7 min: fixed 80-pair table + 40 same, no memory load, clean speech
python sound_perception_EN.py --require-headphones; python push_data.py
# the same test on the experiment's axis, in 0 dB noise
python sound_perception_EN.py --axis dprime --snr 0 --require-headphones; python push_data.py
# colour calibration -> sound calibration -> practice -> 6 blocks
python SFT_WM_nochange_EN.py --require-headphones; python push_data.py
```

`; python push_data.py` sends the session's files to the private GitHub repository as soon as the window closes
(§6b). The self-test line has none: `robot_*` files are never sent.

`--robot --quick` overwrites `data/robot_simple_*`; those files are tracked in the source repository, so in a
route-2 checkout run `git checkout -- data/` afterwards (the bundle ignores `data/`; nothing to restore there).

**Noise.** Since 2026-11-26 the SFT experiment mixes every speech sound into speech-shaped noise at 0 dB (since 2026-12-09; +3 dB before that)
(`SND_SNR_DB = 0.0`, `SFT_WM_nochange_EN.py:51`; reasons and what has not been measured: `DECISIONS.md` 27 and 38 in the
source repository).

Output in `data/`:

```
 <id>_sound_perception.csv / .json                     default run (clean speech, fixed pairs)
 <id>_sound_perception_dprime_snr0.csv / .json         with --axis dprime --snr 0
 <id>_simple_calib_trials.csv                          every calibration trial (snd_snr_db, snd_seed_* columns)
 <id>_simple_calib.json                                fitted L / H for colour (dE) and sound (d'), intervals, warnings
 <id>_simple_main.csv                                  main-task probes
 <id>_SFT_WM_<date>.csv / .psydat / .log               PsychoPy's standard files (all phases)
 <id>_snr/                                             the mixed wavs; never pushed, delete when the disk fills up
```

## 6. GRT experiment (per participant)

```bash
cd Visual_AudioWM
# ~75–90 min: 72 colour + 72 sound Psi trials → 15 practice → 576 main
python GRTv3_ada_EN.py; python push_data.py
python GRTv3_ada_EN.py --audio-device "External Headphones"; python push_data.py
python GRTv3_ada_EN.py --pilot                  # windowed 1024×768, id 'pilot'; push it or not, as you like

# modular version (route 2 only: git checkout modular): same flags, plus
python GRTv3_ada_modular.py --no-headphone-check
```

No PyMC needed. Output `data/<id>_GRTv3_ada_<date>.csv/.psydat/.log`, `data/<id>_GRTv3_ada_<date>_snr/` (every wav
played, ~130 MB — never pushed; each is rebuildable from the logged seed + dB), `…_posterior*.npy`.

## 6b. After every session: the data go to GitHub

Every participant command in this guide ends with `; python push_data.py`. The `;` matters: it runs the push whether
the session finished or was ended with `Esc` (which still saves what was collected).

```bash
python push_data.py              # commit every new or changed file of data/ and push it to the PRIVATE repository
python push_data.py --dry-run    # only list what would be sent
python push_data.py --setup      # once per machine: make the private checkout it pushes through, and test the login
```

What it does (`push_data.py`, docstring at the top):

- **Where the data go.** Only to `shadowcrow0/Visual_AudioWM`, the private repository. Before it commits anything it
  reads the remote of the repository it is about to use and stops if that is not Visual_AudioWM
  (`push_data.py:92`); a checkout of the public VAWM_run is refused by name.
- **From a route-2 checkout of the source repositories** it commits the files of `data/` in that checkout and
  pushes the branch it is on. If the checkout has unpushed commits that are not data, it commits the data and leaves
  the push to you, so that unfinished code is not published because a session ended (`push_data.py:190`).
- **From the public bundle** (`data/` is ignored there on purpose) it copies the files into a second, small
  checkout of the private repository and pushes from that. The checkout is made on first use next to the bundle
  folder, as `Visual_AudioWM_data/`, and holds only `data/` (no stimuli). To keep it somewhere else, write the path
  into `data_repo_path.txt` next to `push_data.py` before the first run.
- **What is sent:** the `.csv`, `.json`, `.psydat`, `.log` and `.npy` files directly in `data/`, added by name.
  **Not sent:** folders (the mixed wavs in `data/<id>_snr/`, about 130 MB a session and rebuildable from the seeds in
  each row), `robot_*` and `BROWSERTEST_*` files (`push_data.py:48`–`49`).
- **Same participant id twice.** `<id>_simple_calib.json` and `<id>_simple_main.csv` carry no date, so a second
  session under the same id replaces them. The script pushes that as a change and prints the file as `CHANGED`; the
  earlier version stays in the repository's history. Better: give every session its own id.
- **No network.** Every git call has a time limit of 3 minutes. If the push fails the script says `NOT pushed`, the
  files stay in `data/`, and the next `python push_data.py` sends them along.

The last line tells you what happened: `pushed to … commit abc1234: 5 new, 0 changed`, or `nothing new`, or
`NOT pushed` with the reason. **Read it before the participant's files are deleted or the machine is handed on.**

**Once per machine: the login.** The push needs git and a GitHub account that may write to the private repository.
```bash
brew install gh
gh auth login                     # choose GitHub.com, HTTPS, and sign in
gh auth setup-git                 # lets git use that login
python push_data.py --setup       # expect:  login: accepted for pushing
```

With an SSH key instead of `gh`: `VAWM_DATA_URL=git@github.com:shadowcrow0/Visual_AudioWM.git python push_data.py --setup`
(the variable is only needed for that first call from the bundle; the checkout remembers the address).
**Whose account.** It does not have to be the owner of the repository. Any account that can push to
`shadowcrow0/Visual_AudioWM` works: the owner, or someone the owner added under the repository's
*Settings → Collaborators* (a collaborator on a personal repository can push). The sign-in above is the same for both.
`python push_data.py --setup` tells you whether the account is accepted before any data exist.

**On a shared lab machine**, a sign-in with a personal account leaves that whole account usable from the machine.
Two ways to limit it to this one repository:

| | who can set it up | what the machine can then reach |
|---|---|---|
| a deploy key with write access (below) | the owner adds the key; nobody's account is stored on the machine | only `Visual_AudioWM` |
| a fine-grained personal access token, repository `Visual_AudioWM`, *Contents: read and write* | the owner | only `Visual_AudioWM` |

A collaborator cannot normally make such a token for a repository in someone else's personal account (the repository
does not show up in the token's repository list); for a collaborator's machine the deploy key is the one that works.
This row is from memory of GitHub's documentation, which could not be opened while this was written; if the
repository does show up in the list, the token is fine.

Deploy key (not run by the author on any machine):

```bash
ssh-keygen -t ed25519 -f ~/.ssh/vawm_data -N "" -C "vawm experiment machine"
cat ~/.ssh/vawm_data.pub              # one line starting with ssh-ed25519
```

The owner pastes that one line into the repository's *Settings → Deploy keys → Add deploy key* and ticks
**Allow write access**. Then add these lines to `~/.ssh/config` (create the file if it is not there):

```
Host github-vawm
    HostName github.com
    User git
    IdentityFile ~/.ssh/vawm_data
    IdentitiesOnly yes
```

and make the data checkout through that name:

```bash
VAWM_DATA_URL=git@github-vawm:shadowcrow0/Visual_AudioWM.git python push_data.py --setup
```

That is for the public bundle (route 1). In a route-2 checkout, point the existing clone at the same name instead:
`git remote set-url origin git@github-vawm:shadowcrow0/Visual_AudioWM.git`.

`push_data.py` (the "after every session" step): its tests ran here against local stand-in repositories (new files,
changed files, the public repository refused, no network, newer commits on the remote); against GitHub, `--setup` and
`--dry-run` ran from a checkout of the private repository and from a clone of the public bundle, and nothing was
pushed by them. **Not tested:** a real push of participant data from an experiment machine, and the login steps.

## 7. Editing parameters in vim — where the knobs are

```
 SFT_WM_nochange_EN.py      lines 36–55   N_PER_LEVEL, P_MATCH, N_WARMUP, N_FILLER, FIT_KW (tune/draws/chains/nutpie),
                                          N_BLOCKS, SETS_PER_BLOCK, PROBES_PER_SET, N_PRACTICE_SETS, RESP_WINDOW,
                                          OTHER_TARGETS_CHANGE, PROV_*, SND_SNR_DB (session SNR; None = clean)
 adaptive_vawm_EN.py        lines 109–115 LEVELS_COLOUR, LEVELS_AUDIO, CALIB_LINK / CALIB_BIAS / CALIB_PLATEAU
                                          (L = the 50 % point, H = 90 % of the plateau; DECISIONS 25)
 GRTv3_ada_EN.py            439–470       N_VALID_PER_CELL, N_INVALID_PER_CELL, BLOCK_SIZE, N_ADAPT_COL/SND, N_PRACTICE
                            864–893       OVERALL_ACC, LAPSE, SND_TOKEN, SNR_LIM, ADAPT_FIX_ARC / ADAPT_FIX_SNR, MASK_*
 grtv3/config.py (modular)  one file      all of the above for GRT, plus CALIB_JOINT (0 = two blocks, 1 = Glavan joint)
```

Line numbers were checked on 2026-11-26; if they have drifted, `grep -n NAME file`. Before and after touching a
number: `python -m pytest tests/test_adaptive_vawm.py` (SFT), `python -m pytest tests/test_grtv3.py` (GRT, modular
branch). Why each number has its value: `DECISIONS.md`. The tests and `DECISIONS.md` are in the source repository
only (route 2 in §0).

## 8. Mac-specific notes

- Retina: PsychoPy reports the logical resolution; `testMonitor` must be defined once (width cm, distance cm, pixels)
  in Monitor Center — `python -c "from psychopy import monitors; m=monitors.Monitor('testMonitor'); m.setWidth(30.0); m.setDistance(57.0); m.setSizePix([1440, 900]); m.save()"` does it from the terminal. The 4° squares depend on it.
- Fullscreen on a laptop with an external display: screen 0 is the one macOS calls main; the scripts open there.
- `Esc` ends a session and saves what was collected (both experiments).
- Keep `data/` on the local disk, not iCloud Drive or OneDrive: both experiments write a wav for every sound played.
- Participant data go to the private Visual_AudioWM repository after every session (§6b), never into the public
  VAWM_run repository.

## 9. If something fails

| symptom | cause | fix |
|---|---|---|
| `[push_data] NOT pushed` | no network, or the login was not accepted (the lines above it say which) | nothing is lost; fix it and run `python push_data.py` again |
| `[push_data] REFUSED` | the checkout it would use does not push to Visual_AudioWM | check `data_repo_path.txt`; it must not point at the VAWM_run folder |
| `[push_data] … also has unpushed commits that are not data` | a route-2 checkout with your own unpushed work | the data are committed; `git push` when your work is ready |
| the `OK` line in §1 shows Python 3.13 or newer | the venv was made without `--python 3.12` | delete `~/venv-vawm`, redo §1 |
| `ModuleNotFoundError: No module named 'psychopy'` | the venv is not active in this terminal | `source ~/venv-vawm/bin/activate` |
| every trial times out, keys do nothing | Input Monitoring not granted | §2, then quit and reopen the terminal |
| the window opens behind the terminal | Accessibility not granted | §2 |
| `[audio] no output device ... matches` | the pinned name is not there (headphones unplugged, different Mac) | `python audio_pick.py`, then `--set` again |
| `SND_SNR_DB = None` in the §0 check or in group `[8]` of §4 | the bundle predates 2026-11-26 | §0: get a refreshed bundle, or use route 2 |
| `ERROR: file or directory not found: tests` | a route-1 bundle, which has no `tests/` | nothing to fix; the tests are in the source repository (route 2) |
| `Repository not found` or `Authentication failed` while cloning Visual_AudioWM | the account has no access to the private repository, or the login was not accepted | use route 1, or ask for access |
