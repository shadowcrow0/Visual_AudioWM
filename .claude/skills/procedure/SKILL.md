---
name: procedure
description: "Write or update the procedure text of the paper for one of the experiments (SFT; GRT with a cue; GRT without a cue; lab or online version) so that every number in it matches what the program does now. Use when the researcher pastes a TODO block or a draft paragraph from the manuscript, asks for the procedure or methods section of an experiment, or asks whether the paper still matches the program."
---

# Procedure text that matches the program

The researcher writes the paper outside this repository and pastes pieces of it here. A pasted TODO block or draft
paragraph is a request for the finished replacement text, not for comments on it: the first time this came up the
reply listed what was wrong with the TODO and the researcher had to ask again for the paragraph.

What to deliver, in this order:

1. **The finished text**: English, paper-ready prose, in a code block so that it can be copied whole. It replaces
   the pasted block completely. Past tense, the terms the manuscript already uses, no file names or variable names.
2. **A table of every number and fact in the text**: what the paper says | the value in the program | `file:line`.
   Check each line with `sed -n '<n>p'` after the last edit of that file.
3. **What differs from the pasted text**, one line each (for example: "eight adaptive trials" in the draft, 10 warm-up
   + 48 calibration trials in the program).
4. **What the program cannot tell**: headphones, monitor, presentation level, participants. Mark these
   `NEEDS AUTHOR INPUT` in the text; do not fill them in.
5. A short replacement TODO that lists only what is still open.

The program is the source of truth, never the old text. Which program: the root `CLAUDE.md` table "What a request is
about" names the files. The lab and the online version of an experiment differ in trial counts and in a few rules
(the online READMEs list the differences), and GRT exists with a cue and without one, so say which version the text
describes and ask once if the request does not make it clear. Trial counts are usually computed, not written out
(`SFT_WM_nochange_EN.py:302-305` builds the calibration plan): compute them, or run the plan block, instead of
copying a number from a comment; comments in the lab scripts have been stale before.

If the reading of the code shows something the researcher would want to decide (an instruction that contradicts the
analysis, a proportion that departs from the cited source), say so after the text in one line each. Do not change the
program as part of this skill.

Save the text and the table to `review/paper/generated/<experiment>_procedure_EN.md` (for example
`sft_procedure_EN.md`), overwrite the earlier version, and commit it as the repository's git rule says. If the text
needs a figure, draw it with matplotlib from the program's numbers (English labels) into `review/paper/figures/`
with the script that draws it next to it. End the reply with the full path of every file written and send each
file to the researcher: a path alone was not enough last time.

The reply around the English text is in Traditional Chinese, short, answer first, as everywhere in this repository.
