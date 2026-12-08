# Running the experiments on Windows from the command line

For someone comfortable with a terminal. Same scripts as the `.bat` files; this makes every step explicit so
nothing depends on a hard-coded path. PowerShell throughout.

Updated 2026-11-26. **Not executed on a Windows machine by the author** (the development container is Linux).
What was checked from there:

- the packages in step 3 resolve on Windows for Python 3.10, 3.11 and 3.12, all as wheels (nothing is compiled);
- the same install, the diagnostics and a simulated session were run on Linux with Python 3.12 and with Python 3.10,
  the two stacks in the table of step 3 (`RUN_ON_LINUX.md`, first table at the top);
- step 1 on Linux, 2026-11-26 (`RUN_ON_LINUX.md`, second table at the top): the `git clone` and `git pull` of 1a
  were run; the zip address of 1b was downloaded with `curl` and does unpack as `VAWM_run-main`; the two `git log`
  lines of 1d were run and the file was searched with `grep` (the fresh clone showed `2026-11-24` and
  `SND_SNR_DB = None`); `debug_adaptivesft_EN.py` was run inside that clone. The layout of 1c was tested on clones of
  local copies of the two repositories, not from GitHub.

Not run at all: every PowerShell line of this file (`Invoke-WebRequest`, `Expand-Archive`, `Select-String`
included), and the GitHub login of 1c.

Python route A below (step 2) is what `setup_pymc_coder.bat` does and what the lab machine uses. Python route B is
new and untested on Windows. Report what breaks, with the exact line.

`push_data.py` (the "after every session" step): its tests ran here against local stand-in repositories (new files,
changed files, the public repository refused, no network, newer commits on the remote); against GitHub, `--setup` and
`--dry-run` ran from a checkout of the private repository and from a clone of the public bundle, and nothing was
pushed by them. **Not tested:** a real push of participant data from an experiment machine, and the login steps.

```
 VAWM_run\
    Visual_AudioWM\     SFT_WM_nochange_EN.py, sound_perception_EN.py, adaptive_vawm_EN.py, sft_noise.py,
                        audio_pick.py, debug_adaptivesft_EN.py, GRTv3_ada_EN.py, stimuli\, data\ (output)
    adaptiveSFT\        the model-fitting package (PyMC race model) the SFT calibration imports
```

## 0. What has to be on the machine

| | why | check |
|---|---|---|
| a Python with PsychoPy (route A or B in step 2) | everything is run with that one `python.exe`, stored in `$py` | step 2 |
| git (optional for the public bundle, required for the source repositories) | to get and update this folder; without it, download the zip (step 1b) | `git --version` |
| headphones | over speakers the delivered SNR is not the configured SNR, and since 2026-11-26 every SFT sound is in noise | plugged in before step 4 |

## 1. Get the code

Two routes, numbered so they are not confused with the lettered Python routes of step 2. Both end inside a folder
`VAWM_run\` that holds `Visual_AudioWM\` and `adaptiveSFT\` side by side, which is what every later step assumes.

| | route 1 (1a or 1b): the public run bundle | route 2 (1c): the two source repositories |
|---|---|---|
| repository | `shadowcrow0/VAWM_run` | `shadowcrow0/Visual_AudioWM` (private) and `shadowcrow0/adaptiveSFT` |
| GitHub login | none | an account with access to Visual_AudioWM |
| code you get | whatever was last bundled, so it can be behind the source | always current |
| what is in it | the run files only: scripts, `stimuli\`, an empty `data\`, these guides, the numbered `.bat` files | everything, also `tests\`, `DECISIONS.md` and the `modular` branch; no numbered `.bat` files |
| meant for | an experiment machine | development, or when the bundle is behind |

**1a. Route 1 with git**

```powershell
git clone https://github.com/shadowcrow0/VAWM_run.git
cd VAWM_run
```

Later updates: `git pull` in the same folder. The bundle's `.gitignore` excludes `Visual_AudioWM/data/*`,
`Visual_AudioWM/audio_device.txt` and `psychopy_path.txt`, so a pull leaves the collected data and the machine's
settings alone.

**1b. Route 1 without git** (nothing to install; PowerShell downloads and unpacks the current snapshot)

```powershell
cd $HOME\Documents
Invoke-WebRequest -Uri https://github.com/shadowcrow0/VAWM_run/archive/refs/heads/main.zip -OutFile VAWM_run.zip
Expand-Archive -Path VAWM_run.zip -DestinationPath . -Force
Rename-Item VAWM_run-main VAWM_run        # the zip unpacks as VAWM_run-main
cd VAWM_run
```

To update later, repeat 1b into a fresh folder and copy your `Visual_AudioWM\data\`, `psychopy_path.txt` and
`Visual_AudioWM\audio_device.txt` across (or just download again and redo steps 2 to 4; they take a few minutes).

If you would rather have git: `winget install --id Git.Git -e` in an administrator PowerShell, then open a new
window and use 1a.

**1c. Route 2** (git and a GitHub login)

```powershell
mkdir VAWM_run
cd VAWM_run
git clone https://github.com/shadowcrow0/Visual_AudioWM.git
git clone https://github.com/shadowcrow0/adaptiveSFT.git
```

The same with SSH: `git clone git@github.com:shadowcrow0/Visual_AudioWM.git` and
`git clone git@github.com:shadowcrow0/adaptiveSFT.git`. Over HTTPS, Git for Windows opens a GitHub sign-in window
(or asks for your user name and a personal access token, not the account password); over SSH the key must be
registered with your account. The inner folder names must stay as they are: the scripts look for a sibling called
exactly `adaptiveSFT` (`adaptive_vawm_EN.py:61`). The outer folder may have any name. Later updates, from
`VAWM_run\`:

```powershell
git -C Visual_AudioWM pull         # default branch: main
git -C adaptiveSFT pull            # default branch: master
```

**1d. Check what you got** (from `VAWM_run\`)

```powershell
git log -1 --format=%ad --date=short                                               # 1a: date of the bundle commit
git -C Visual_AudioWM log -1 --format=%ad --date=short                             # 1c: date of the source commit
Select-String -Path Visual_AudioWM\SFT_WM_nochange_EN.py -Pattern '^SND_SNR_DB'    # every route (1b has no date to show)
```

Expect the last line to show line 51 of the file as `SND_SNR_DB = 0.0` (and the comment that follows it). If it
shows `SND_SNR_DB = None`, the bundle predates 2026-11-26, the day the session SNR was set: the experiment would play
every sound without noise, and the guides inside the bundle are the older ones. Ask for the bundle to be refreshed
(`make_run_bundle.py:4`, run in the source repository) and get it again, or use 1c. On 2026-11-26 a fresh clone
(1a) showed `2026-11-24` and `None`; the bundle was refreshed later the same day (commit `67a437f`) and has
shown `3.0` since. The value shows up a second time in step 5, in group `[8]` of
`debug_adaptivesft_EN.py`.

Participant data in `Visual_AudioWM\data\` never go into the public VAWM_run repository; `& $py push_data.py` sends
them to the private Visual_AudioWM repository after every session, from either route (step 6b).

## 2. Choose the Python: `$py`

Do **one** of the two. Both end with `$py` pointing at a `python.exe`; every later step is the same.

### Route A — Standalone PsychoPy (the lab machine's setup)

Install Standalone PsychoPy 2024.2 or newer from psychopy.org. Its own `python.exe` already has PsychoPy, numpy,
scipy, pandas and psychtoolbox; step 3 adds PyMC, nutpie and `adaptivesft` next to it.

Newer builds do not all put `python.exe` in the same place. Let PowerShell look:

```powershell
$py = (Get-ChildItem "C:\Program Files\PsychoPy*", "$env:LOCALAPPDATA\Programs\PsychoPy*", "${env:ProgramFiles(x86)}\PsychoPy*" `
        -Recurse -Filter python.exe -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
$py
```

If that prints nothing: open PsychoPy Coder, click the **Shell** tab at the bottom, run
`import sys; print(sys.executable)`, and copy the path:

```powershell
$py = "C:\...\python.exe"      # the path Coder printed
```

PsychoPy adds `<its preferences folder>\packages` to `sys.path`. Installing with `--user` while `PYTHONUSERBASE`
points there puts the packages where both the command line and Coder / Builder see them:

```powershell
& $py -c "from psychopy.preferences import prefs; print(prefs.paths['userPrefsDir'])"
# usually C:\Users\<you>\AppData\Roaming\psychopy3
$env:PYTHONUSERBASE = "$env:APPDATA\psychopy3\packages"     # use <the printed folder>\packages if it differs
$pipargs = @("-m", "pip", "install", "--user")
```

### Route B — a separate Python 3.12 environment (no Standalone PsychoPy, no Coder / Builder)

Use this on a machine that has no PsychoPy yet and will only run the scripts from the terminal. It is the same
environment as the Linux and Mac guides build.

```powershell
winget install --id astral-sh.uv -e          # then open a new PowerShell window
uv venv --seed --python 3.12 $HOME\venv-vawm      # --seed puts pip into the venv; step 3 uses it
$py = "$HOME\venv-vawm\Scripts\python.exe"
uv pip install --python $py psychopy psychtoolbox
$pipargs = @("-m", "pip", "install")
```

Always pass `--python 3.12`: PsychoPy 2026.2 declares support for 3.10 to 3.12 only, and uv does not stop you from
using a newer one.

### Both routes: confirm and remember

```powershell
& $py --version                                              # 3.10, 3.11 or 3.12
& $py -c "import psychopy; print(psychopy.__version__)"
Set-Content -Path psychopy_path.txt -Value $py               # the .bat files read this, so both ways stay in sync
```

`$py`, `$pipargs` and `$env:` settings last for the current PowerShell window only. In a new window, set `$py`
again (`$py = Get-Content psychopy_path.txt`) and, on route A, `$env:PYTHONUSERBASE` as above.

## 3. Install the fitting stack (SFT only; the GRT experiment does not need it)

```powershell
& $py @pipargs --upgrade pip
& $py @pipargs "pymc>=5.20" nutpie arviz numba pytest
& $py @pipargs --no-deps -e .\adaptiveSFT
& $py -c "import sys, pymc, nutpie, arviz, numba, adaptivesft; print('OK python', sys.version.split()[0], 'pymc', pymc.__version__, 'nutpie', nutpie.__version__)"
```

Takes 3–10 minutes the first time. pip picks the newest versions that support the Python it runs under, so what the
`OK` line shows depends on `& $py --version` (resolved on 2026-11-26):

| Python | PyMC | nutpie | ArviZ |
|---|---|---|---|
| 3.12 | 6.4.0 | 0.16.11 | 1.3.0 |
| 3.11 | 5.28.5 | 0.16.8 | 0.23.4 |
| 3.10 | 5.25.1 | 0.15.2 | 0.23.4 |

All three rows work with the scripts (the 3.12 and 3.10 stacks were run on Linux). Write the versions from the `OK`
line into the lab log. If the last line fails on `nutpie`, send the output of `& $py --version`; the fallback is
`FIT_KW = dict(..., nuts_sampler="pymc")` in `SFT_WM_nochange_EN.py` (slower fits, same model).

## 4. Audio: find and pin the headphones

```powershell
cd Visual_AudioWM
& $py audio_pick.py                       # table of output devices, and the one that would be chosen
& $py audio_pick.py --probe --beep        # also open each device, then play a 1 s tone on the chosen one
& $py audio_pick.py --set "Headphones"    # pin by (part of) the device name -> audio_device.txt
```

- The automatic choice looks for a name containing `headphone`, `headset`, `earphone`, `earbud`, `airpods` or `buds`
  (`audio_pick.py:42`). `Speakers (USB Audio Device)` or a brand-only name does **not** match.
- A device you name yourself is trusted as it is (`audio_pick.py:203`): pin it with `--set`, or pass
  `--audio-device "NAME"`. `--require-headphones` and the GRT script's built-in headphone requirement then pass,
  so there is no reason to drop the flag.

The device name is written into every data row (`audio_device`). Turn off Windows audio enhancements and spatial
sound for that device (Sound settings → device properties); they change the noise.

**Volume: 65 dB, set once with a sound level meter** (researcher's decision, 2026-12-08). Every stimulus is
normalised to the same digital level, but how loud that is at the ear depends on this machine's volume setting and on
the headphones; the program cannot know it. To fix it:

```
& $py audio_pick.py --level          # 60 s of steady noise at exactly the stimuli's level
```

Hold the microphone of a sound level meter against the headphone cushion (A-weighting, "slow"), and move the system
volume until the meter reads 65 dB. Write the volume number down, check it before every session, and do not touch it
during one. A hand-held meter against the cushion is good to a few dB; an artificial ear / coupler is the proper
tool. Redo this whenever the headphones, the sound card or the machine changes. Nobody has run `--level` on a real
machine yet (the development container has no PsychoPy).

## 5. Check the whole chain

```powershell
& $py debug_adaptivesft_EN.py
$LASTEXITCODE                              # 0 = everything passed
& $py -m pytest -q tests                   # 45 tests, under a minute; route 2 (1c) only, the bundle has no tests\
```

Nine numbered groups `[0]`–`[8]`: environment and packages, `adaptiveSFT` found, imports, which calibration methods
are available, a simulated calibration without a window, a short real PyMC fit, a window test, the audio device and
calibration settings, and the noise mixer. Every line should start with `✔`; a `✘` line prints the fix. Group `[8]`
must show `SND_SNR_DB = 0.0 (every sound mixed at that SNR)`. That line gets a `✔` whatever the value is
(`debug_adaptivesft_EN.py:364`), so read it: `SND_SNR_DB = None (clean tokens)` means an old bundle (step 1d).

## 6. Run

```powershell
# self-test with a simulated participant, no window, under a minute
& $py SFT_WM_nochange_EN.py --robot --quick

# pure perception, no memory load
& $py sound_perception_EN.py --require-headphones; & $py push_data.py                          # ~7 min, fixed 80 pairs + 40 same, clean speech
& $py sound_perception_EN.py --axis dprime --snr 0 --require-headphones; & $py push_data.py    # the experiment's axis, in 0 dB noise

# SFT experiment: colour calibration -> sound calibration -> practice -> 6 blocks
& $py SFT_WM_nochange_EN.py --require-headphones; & $py push_data.py

# GRT experiment
& $py snr_runtime.py                                 # noise-mixer self-check
& $py GRTv3_ada_EN.py; & $py push_data.py
```

`; & $py push_data.py` sends the session's files to the private GitHub repository as soon as the window closes
(step 6b). The self-test line has none: `robot_*` files are never sent. The `.bat` files of the bundle
(`4_…`, `4c_…`, `5_run_experiment.bat`, `6_run_grt.bat`) do the same at their end, and `7_push_data.bat` does only
the push.

`--robot --quick` overwrites `data\robot_simple_*`, which are tracked in the source repository; in a route-2 (1c)
checkout run `git checkout -- data/` afterwards (the bundle ignores `data\`; nothing to restore there).

**Noise.** Since 2026-11-26 the SFT experiment mixes every speech sound into speech-shaped noise at 0 dB (since 2026-12-09; +3 dB before that)
(`SND_SNR_DB = 0.0`, `SFT_WM_nochange_EN.py:51`; reasons and what has not been measured: `DECISIONS.md` 27 and 38 in the
source repository). `sound_perception_EN.py` is clean unless `--snr` is given.

Output lands in `Visual_AudioWM\data\`:

```
 <id>_sound_perception.csv / .json                     default run (clean speech, fixed pairs)
 <id>_sound_perception_dprime_snr0.csv / .json         with --axis dprime --snr 0
 <id>_simple_calib_trials.csv                          every calibration trial (snd_snr_db, snd_seed_* columns)
 <id>_simple_calib.json                                fitted L / H per dimension, 50 % point and plateau with intervals, warnings
 <id>_simple_main.csv                                  main-task probes
 <id>_SFT_WM_<date>.csv / .psydat / .log               PsychoPy's standard files
 <id>_snr\                                             the mixed wavs; never pushed, delete when the disk fills up
                                                       (each is rebuildable from the SNR and seed logged in its row)
```

## 6b. After every session: the data go to GitHub

Every participant command in this guide ends with `; & $py push_data.py`. The `;` matters: it runs the push whether
the session finished or was ended with `Esc` (which still saves what was collected).

```powershell
& $py push_data.py              # commit every new or changed file of data\ and push it to the PRIVATE repository
& $py push_data.py --dry-run    # only list what would be sent
& $py push_data.py --setup      # once per machine: make the private checkout it pushes through, and test the login
```

What it does (`push_data.py`, docstring at the top):

- **Where the data go.** Only to `shadowcrow0/Visual_AudioWM`, the private repository. Before it commits anything it
  reads the remote of the repository it is about to use and stops if that is not Visual_AudioWM
  (`push_data.py:92`); a checkout of the public VAWM_run is refused by name.
- **From a route-2 (1c) checkout of the source repositories** it commits the files of `data\` in that checkout and
  pushes the branch it is on. If the checkout has unpushed commits that are not data, it commits the data and leaves
  the push to you, so that unfinished code is not published because a session ended (`push_data.py:190`).
- **From the public bundle** (`data\` is ignored there on purpose) it copies the files into a second, small
  checkout of the private repository and pushes from that. The checkout is made on first use next to the bundle
  folder, as `Visual_AudioWM_data\`, and holds only `data\` (no stimuli). To keep it somewhere else, write the path
  into `data_repo_path.txt` next to `push_data.py` before the first run.
- **What is sent:** the `.csv`, `.json`, `.psydat`, `.log` and `.npy` files directly in `data\`, added by name.
  **Not sent:** folders (the mixed wavs in `data\<id>_snr\`, about 130 MB a session and rebuildable from the seeds in
  each row), `robot_*` and `BROWSERTEST_*` files (`push_data.py:48`–`49`).
- **Same participant id twice.** `<id>_simple_calib.json` and `<id>_simple_main.csv` carry no date, so a second
  session under the same id replaces them. The script pushes that as a change and prints the file as `CHANGED`; the
  earlier version stays in the repository's history. Better: give every session its own id.
- **No network.** Every git call has a time limit of 3 minutes. If the push fails the script says `NOT pushed`, the
  files stay in `data\`, and the next `& $py push_data.py` sends them along.

The last line tells you what happened: `pushed to … commit abc1234: 5 new, 0 changed`, or `nothing new`, or
`NOT pushed` with the reason. **Read it before the participant's files are deleted or the machine is handed on.**

**Once per machine: the login.** The push needs git and a GitHub account that may write to the private repository.
```powershell
winget install --id Git.Git -e          # if `git --version` fails; then open a new PowerShell window
& $py push_data.py --setup              # a browser window asks you to sign in to GitHub (Git Credential Manager);
                                        # expect:  login: accepted for pushing
```

Git for Windows keeps the login in the Windows Credential Manager, so the sign-in is asked once per Windows user.
A machine set up without git (step 1b) needs the `winget` line: the experiment runs without git, the push does not.
**Whose account.** It does not have to be the owner of the repository. Any account that can push to
`shadowcrow0/Visual_AudioWM` works: the owner, or someone the owner added under the repository's
*Settings → Collaborators* (a collaborator on a personal repository can push). The sign-in above is the same for both.
`& $py push_data.py --setup` tells you whether the account is accepted before any data exist.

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

```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\vawm_data -C "vawm experiment machine"     # press Enter twice: no passphrase
Get-Content $HOME\.ssh\vawm_data.pub     # one line starting with ssh-ed25519
```

The owner pastes that one line into the repository's *Settings → Deploy keys → Add deploy key* and ticks
**Allow write access**. Then add these lines to `$HOME\.ssh\config` (create the file if it is not there):

```
Host github-vawm
    HostName github.com
    User git
    IdentityFile ~/.ssh/vawm_data
    IdentitiesOnly yes
```

and make the data checkout through that name:

```powershell
$env:VAWM_DATA_URL = "git@github-vawm:shadowcrow0/Visual_AudioWM.git"; & $py push_data.py --setup
```

That is for the public bundle (route 1). In a route-2 checkout, point the existing clone at the same name instead:
`git remote set-url origin git@github-vawm:shadowcrow0/Visual_AudioWM.git`.

## 7. The knobs, and where they live

| what | file | line / name |
|---|---|---|
| colour levels, calibration model (ogival + b0), plateau fraction | `adaptive_vawm_EN.py` | `LEVELS_COLOUR`, `CALIB_LINK`, `CALIB_BIAS`, `CALIB_PLATEAU` (lines 109–115) |
| sound levels | `adaptive_vawm_EN.py` | `LEVELS_AUDIO` (line 110) |
| session SNR for the SFT sounds (0.0 dB; None = clean) | `SFT_WM_nochange_EN.py` | `SND_SNR_DB` (line 51) |
| trial counts, response window, fit settings | `SFT_WM_nochange_EN.py` | header, lines 36–55 |

The reasons behind every value are in `DECISIONS.md` of the source repository; the single-source table is
`ARCHITECTURE.md` §3 there. Change a value in one place only.

## 8. If something fails

| symptom | cause | fix |
|---|---|---|
| `[push_data] NOT pushed` | no network, or the login was not accepted (the lines above it say which) | nothing is lost; fix it and run `& $py push_data.py` again |
| `[push_data] git is not installed` | the machine was set up by step 1b | `winget install --id Git.Git -e`, new window, `& $py push_data.py --setup` |
| `[push_data] REFUSED` | the checkout it would use does not push to Visual_AudioWM | check `data_repo_path.txt`; it must not point at the VAWM_run folder |
| `[push_data] … also has unpushed commits that are not data` | a 1c checkout with your own unpushed work | the data are committed; `git push` when your work is ready |
| `pip` SSL / proxy errors | institutional network | add `--proxy http://...` to the pip line, or install from a hotspot once |
| `ModuleNotFoundError: pymc` when run from Coder but not from the terminal (route A) | `PYTHONUSERBASE` differs | step 2 route A: use the folder Coder prints, redo step 3 |
| `No module named pip` (route B) | the venv was made without `--seed` | `& $py -m ensurepip --upgrade` |
| every `& $py ...` line fails at the `&` | new PowerShell window, `$py` is empty | `$py = Get-Content psychopy_path.txt` |
| `audio_pick.py` lists only `Microsoft Sound Mapper` / `Primary Sound Driver` | no PortAudio device named after the headphones | select the headphones in Windows sound settings, pin that generic device with `--set`, confirm with `--beep` |
| window opens then closes at once | an exception before the first frame | run again from the terminal; the traceback is in the window you ran it from |
| `PsychoPy python not found` from a `.bat` | step 2 not done | `psychopy_path.txt` with the path, or run the `.bat` and paste it when asked |
| `SND_SNR_DB = None` in step 1d or in group `[8]` of step 5 | the bundle predates 2026-11-26 | step 1d: get a refreshed bundle, or use route 2 (1c) |
| `ERROR: file or directory not found: tests` | a route-1 bundle, which has no `tests\` | nothing to fix; the tests are in the source repository (1c) |
| `Repository not found` or `Authentication failed` while cloning Visual_AudioWM | the account has no access to the private repository, or the login was not accepted | use route 1, or ask for access |
