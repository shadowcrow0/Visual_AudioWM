# SFT procedure (lab version) — text for the paper, and where each number comes from

2026-12-25. Made with the skill `procedure`. Describes the LAB program `SFT_WM_nochange_EN.py` as it stands at this
commit (after DECISIONS 44 and 45: the instruction asks for speed and accuracy). The online version differs in trial
counts (30 warm-up + 72 calibration trials per dimension, 1 practice set + 4 sets); it is not what this text describes.
Figure: `review/paper/figures/fig19_sft_procedure.png` (drawn by `make_fig19_sft_procedure.py` next to it).

## Text

```
SFT procedure

A session consisted of colour calibration, sound calibration, and the main task, in that order (Figure X-A). All three parts used the same study-probe structure (Figure X-B). A study phase began with a 300-ms fixation cross. Two coloured squares were then shown one after the other, to the left and then to the right of fixation, for 1 s each, followed by two spoken syllables for 1 s each, so that a study phase lasted 4.3 s. Each probe began with a 300-ms fixation cross, followed by one coloured square at the centre of the screen presented together with one syllable for 1 s. Each probe tested one of the two studied items, chosen at random. Participants pressed Y on the keyboard if both the colour and the sound of the probe had been studied, and N if at least one of them was different. Responses were accepted from probe onset for up to 3 s, and response time was measured from probe onset. All syllables were presented in speech-shaped noise at a signal-to-noise ratio of 0 dB. Participants were instructed to answer as quickly and as accurately as possible.

Calibration. The salience levels of the two dimensions were set for each participant in two separate blocks, colour first. A calibration trial consisted of one study phase followed by one probe. Each block began with 10 warm-up trials with feedback ("Correct" or "Wrong", 800 ms), followed by 48 trials without feedback. Of these, 30 were trials in which the probe differed from the studied item on the calibrated dimension (six difference levels, 5 trials each; colour: ΔE76 = 8, 14, 20, 28, 45, and 70; sound: d′ = 0.4, 0.9, 1.5, 2.3, 3.3, and 4.5), 10 were trials in which the probe matched a studied item, and 8 were filler trials in which the other dimension was changed. The "different" trials with a response time between 0.15 and 3 s were fitted with a log-normal race model after the block. The low salience level (L) was defined as the difference at which the fitted model predicts a "different" response on 50% of trials, and the high salience level (H) as the difference at which the drift-rate separation reaches 90% of its fitted ceiling. Posterior medians were used, and both levels were restricted to the tested range.

Main task. After two practice sets with feedback, participants completed 6 blocks of 14 sets without feedback. A set consisted of one study phase followed by 16 probes in random order (Figure X-C): 4 probes in which both features matched a studied item, 2 probes of each of the four single-change types (the colour or the sound replaced by its H or L foil), and 1 probe of each of the four double-change types (HH, HL, LH, and LL). These are the presentation rates recommended by Houpt et al. (2014, Table 3) for target-distractor discrimination designs, in which each of the 16 cells of the double factorial design appears on 1/16 of the trials, so that the state of one dimension does not predict the state of the other. Because a matching feature has only one level in the present task, cells that differ only in target salience were merged. A session therefore contained 1,344 probes, 84 in each double-change cell.

Figure X. Procedure of the SFT experiment. (A) Order of the parts of a session and the number of trials in each. (B) Timeline of one study phase and one probe; box widths correspond to durations, and the hatched bar marks the response window. In the main task one study phase was followed by 16 probes, in calibration by one. (C) Number of probes of each type within a set of 16. A = the studied feature; H and L = a foil at the participant's high or low salience level.
```

## Where each number comes from

Lines checked with `sed -n '<n>p'` on 2026-12-25. `S` = `SFT_WM_nochange_EN.py`, `A` = `adaptive_vawm_EN.py`.

| In the text | In the program | Where |
|---|---|---|
| order: colour calibration, sound calibration, main task | `calibrate("colour")`, then `calibrate("audio")`, then practice and blocks | `S:449-450`, `S:462-466` |
| fixation 300 ms | `present(fix.draw, 0.3)` | `S:126` (study), `S:141` (probe) |
| two squares, left then right, 1 s each | `present(patch_l.draw, 1.0)`, `present(patch_r.draw, 1.0)` | `S:128`, `S:130` |
| two syllables, 1 s each | `present(None, 1.0, play=s1)`, `... s2` | `S:131-132` |
| study phase 4.3 s | 0.3 + 4 x 1.0 (computed) | `S:126-132` |
| probe: square on the centre + syllable, 1 s | loop until `clock.getTime() < 1.0` | `S:148` |
| one of the two studied items at random | `which = int(rng.integers(2))`; `rng.choice(p)` per probe | `S:256`, `S:415` |
| keys Y / N | `kb.getKeys(["y", "n"], ...)` | `S:136` |
| responses up to 3 s from probe onset | `RESP_WINDOW = 3.0`; clock reset at probe onset | `S:47`, `S:155` |
| noise at 0 dB SNR | `SND_SNR_DB = 0.0` | `S:51` |
| "as quickly and as accurately as possible" | calibration page and every main block | `S:317`, `S:465` |
| 10 warm-up trials with feedback | `N_WARMUP = 10` | `S:39`, `S:302` |
| feedback 800 ms | `present(msg.draw, 0.8)` | `S:169` |
| 30 "different" trials: 6 levels x 5 | `N_PER_LEVEL = 5`, six levels | `S:37`, `S:303` |
| 10 match trials | `round(30 x (1/4) / (3/4))` = 10 (computed) | `S:38`, `S:304` |
| 8 filler trials | `N_FILLER = 8` | `S:40`, `S:305` |
| 48 trials without feedback | 30 + 10 + 8 (computed) | `S:303-305` |
| colour levels ΔE76 8, 14, 20, 28, 45, 70 | `LEVELS_COLOUR` | `A:109` |
| sound levels d′ 0.4 ... 4.5 | `LEVELS_AUDIO` | `A:110` |
| fit uses "different" trials with RT 0.15-3 s | `RT_MIN, RT_MAX = 0.15, 3.0`; the filter | `S:42`, `S:349-350` |
| log-normal race model | `fit_lnrm_v2(link="ogival", L="estimate", bias=True)` | `A:362` |
| L = 50% point, H = 90% of the ceiling | `find_points(trace, plateau=CALIB_PLATEAU)`, `CALIB_PLATEAU = 0.9` | `A:363`, `A:115` |
| posterior medians, restricted to the tested range | `fit_points` (medians; clip to the lowest / highest level) | `A:345` and the lines after it |
| 2 practice sets with feedback | `N_PRACTICE_SETS = 2` | `S:46`, `S:462` |
| 6 blocks of 14 sets | `N_BLOCKS = 6`, `SETS_PER_BLOCK = 14` | `S:43-44` |
| 16 probes per set: 4 / 2 x 4 / 1 x 4 | `PROBES_PER_SET = 16`; the plan of `set_probes` | `S:45`, `S:414` |
| 1,344 probes, 84 per double-change cell | 6 x 14 x 16; 6 x 14 x 1 (computed) | `S:43-45`, `S:414` |
| Houpt et al. (2014), Table 3: 16 cells at 1/16 | read in the paper's PDF (`review/papers/Houpt_etal_2014_SFT_tutorial.pdf`, p. 325) | not in the program |

## What differs from the TODO block that was pasted (2026-12-23)

- "eight adaptive trials": the program has 10 warm-up + 48 calibration trials per dimension, and the levels are fixed
  (constant stimuli, fitted once after the block), not adapted trial by trial.
- "program has 72 calibration trials per dimension": that is the ONLINE version; the lab program has 48.
- "16 practice trials": 2 practice sets x 16 probes = 32.
- "Cedrus response box": the keyboard, Y and N.

## NEEDS AUTHOR INPUT (the program cannot tell)

- Apparatus: headphones, monitor, viewing distance, presentation level.
- Whether the lab or the online version is the one reported.
- Houpt et al. (2014, p. 326) advise recomputing the contingencies when the design is used for a same-different task.
  With the rates above the two dimensions still do not predict each other (a changed colour comes with a changed sound
  on half of the trials, and so does an unchanged one), but "same" is the correct answer on 25% of probes only.
  Whether to say so in the paper is the author's decision.
- Condition labels: define the two letters as (colour, sound) in the paper; the program's own names are not in one order
  (DECISIONS 37).
- Data collected before 2026-12-23 were collected under "speed is not important" (DECISIONS 44).

## Replacement TODO

```
[TODO: SFT procedure. Checked against SFT_WM_nochange_EN.py (lab version), 2026-12-25. Still open: (1) confirm that the lab version, not the online version, is the one reported; (2) Houpt et al. (2014, p. 326): decide whether to report that "same" probes are 25% of trials; (3) define the two-letter condition labels as (colour, sound); (4) apparatus: headphones, monitor, presentation level.]
```
