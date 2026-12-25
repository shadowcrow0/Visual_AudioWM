# Readability rubric (100 points) — the reader is a PsychoPy Builder user

Every rater uses this file unchanged, so that scores of different programs can be compared.

## The reader

A psychology researcher who builds experiments in **PsychoPy Builder** and writes **Code Components**.
- Thinks in Builder's terms: Experiment Settings; the Flow (routines and loops); a Routine with its Components
  (Text, Image, Polygon, Sound, Keyboard, Mouse), each with start / duration / properties; a Code Component with the
  tabs Before Experiment, Begin Experiment, Begin Routine, Each Frame, End Routine, End Experiment; a conditions file
  driving a loop; `thisExp.addData`.
- Python: comfortable with variables, lists, dicts, if / for / while, calling functions, f-strings, numpy basics.
  Can follow a short function. NOT comfortable with: classes they must read to follow the flow, closures (functions
  defined inside functions that share variables), generators, decorators, context managers, lambda-heavy code,
  exec / AST tricks, module globals swapped at run time.
- JavaScript: has seen the JS tab of a Code Component (PsychoJS). NOT comfortable with: promises / async / await,
  callbacks nested in callbacks, DOM event handlers, arrow-function chains, plugin classes.
- Opens the file in an editor and uses Ctrl-F. Does not use grep, an IDE's "go to definition", or a debugger.
- Has ONLY the code file(s). Do not assume they read any separate document.

## What you may read

Only the program files named in your task and the metrics file given to you. Do NOT read `PROGRAM_MAP.md`,
`program_map/`, `TODO.md`, `DECISIONS.md`, `ARCHITECTURE.md`, `CLAUDE.md`, any README, or `review/`: the score is for
the code as this reader meets it. (You may open another code file only to check whether a name is used or defined
there.)

## How to score

For each criterion start from the full marks and SUBTRACT. Every subtraction carries evidence `file:line` that you
checked with `sed -n '<n>p'`. No subtraction without evidence; no points for good intentions. Use the anchors; do
not round toward a comfortable middle. If you cannot decide between two values, take the lower and say so.
A "unit" is a function, OR a block set off by a visible marker comment (for example
`# --- Prepare to start Routine "task" ---`), whichever the reader would experience as one piece.

### A. Finding things — 20 points (a practical test, not an opinion)
Do the six find-tasks listed in your task. For each: start from the word this reader would type into Ctrl-F (a word
on the participant's screen, a routine or component name, a data-column name, an obvious English word such as
"feedback"), and record: the word(s) tried, how many hits, how many lines had to be read to be sure, the final
`file:line`. Score each task:
- 3.33 = first or second search word lands on the place (or a named constant that obviously controls it)
- 2 = found, but only by guessing an internal name, or after reading more than about 100 lines, or the value is
  split over several places
- 1 = found only by following the code through two or more indirections
- 0 = this reader would not find it, or would change the wrong place
Sum, round to one decimal.

### B. Fits the Builder way of thinking — 20 points
Can each part be placed as: settings / flow (loop) / routine / component / one of the code tabs?
- 18–20: every part is labelled so; hand-written code sits where a Code Component tab would be and says so
- 13–17: the structure is there but the reader must infer which part is which
- 7–12: the flow is carried by constructs outside Builder's model (functions calling functions, a timeline built by
  pushing objects, callbacks) but is written top-to-bottom in running order with section comments
- 0–6: the running order cannot be read from top to bottom; closures / async / classes / run-time swapping carry the
  main flow with no bridge for this reader
Name each construct that cost points, once, with the line where the reader first meets it.

### C. Changing a value safely — 15 points
- Are the values a researcher changes (durations, counts, sizes, texts, criteria) named, in one place, with units?
- Use the metric "numeric literals not 0/1/2 outside ALL-CAPS assignments" as the starting list, then READ a sample
  of at least 20 of them (or all, if fewer) and say what share are real "bare numbers in the logic" versus harmless
  (indices, colours in a table, maths constants). Report the share.
- Values that must be edited in two or more places to stay consistent: list each.
Anchors: 13–15 one named place, units stated, no hidden second copy; 8–12 mostly named, some bare numbers or one
duplicated value; 3–7 many bare numbers, or several values duplicated; 0–2 values scattered, no names.

### D. Size of the pieces — 15 points (mostly from the metrics file)
Anchors: 13–15 no unit over 60 lines, nesting ≤ 3, few lines over 120 characters; 9–12 some units of 60–150 lines or
nesting 4; 4–8 a unit of several hundred lines that HAS internal markers, or nesting 5–6, or very many long lines;
0–3 a unit of several hundred lines or more with no internal markers.
Report: the three longest units as the reader experiences them (see "unit"), the deepest nesting with its line, the
share of lines over 120 characters.

### E. Names — 10 points
Subtract for: a name that says something other than what it holds (give both), the same thing under two names, two
things under one name, one- or two-letter names outside a 5-line scope, underscore-prefixed temporaries that live
across more than a screen. Sample at least 30 names.

### F. Comments — 10 points
Subtract for: a comment that is wrong today (verify each one you count against the code), comments that restate the
code, a hard passage (per the reader above) with no comment, comment language or jargon this reader cannot follow.
Credit only what is there: comments that say WHY. Report the count of wrong comments you verified.

### G. Leftovers — 10 points
Unused imports / variables / functions, branches that cannot be reached, duplicated blocks (name the two line
ranges), switches that are set and never read. Verify "unused" with a search over the repository's code files
(excluding `archive/`).

## Also report (not scored)

- **Blockers**: up to five places where this reader would stop and not be able to continue alone, each `file:line`
  with one sentence on what they would not understand.
- **What helps most**: up to three things in the code that make it easier than its size suggests.
- **Cheapest improvements**: up to five changes that would raise the score most for the least change, each with the
  criterion it affects and a rough guess of points. DESCRIBE only; change nothing.
- **How sure**: give the total as a range (for example 58–64) and say which criterion you are least sure about.
- For a file that is Builder output edited by hand: of the points subtracted, roughly what share comes from generated
  boilerplate and what share from hand-written code.

## Output

Write ONE report file (path given in your task), in Traditional Chinese, plain words, text only (headings, tables,
lists; no figures, no ASCII diagrams). Code names stay as written, in backticks. Do not mention any AI tool or model
name. No personal names or e-mail addresses (if a path in the code contains a user name, do not copy it).
First lines of the report: a table `criterion | max | score` with the total, then the evidence per criterion.

Read-only for the repository: edit nothing, create nothing there, no git command that changes state, run no session
and no tests. Final message back (short): total and range, the seven scores, the three largest subtractions with
`file:line`, the six find-task scores.
