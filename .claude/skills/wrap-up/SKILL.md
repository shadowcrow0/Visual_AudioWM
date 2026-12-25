---
name: wrap-up
description: "Close a piece of work with a status list: every new or changed file with its full path, what was actually run and with what result, what was only edited, and the steps that are left for the researcher. Use when the researcher asks to wrap up, asks what is still to do or what was not tested, or at the end of a session in which several things were changed."
---

# Wrap-up: what was done, what was run, what is left

The researcher comes back to a session after hours and needs to see at a glance what state things are in. Two things
have gone missing before: where a generated file was, and which steps outside the code were still open (a lab script
that had only been compiled, a Pavlovia project that did not exist yet).

Answer in Traditional Chinese with four short parts.

1. **Files**: every file created or changed since the session's first commit (`git log --stat` from that commit, plus
   `git status`), grouped by repository, each with its full absolute path. Files the researcher is meant to open
   (figures, texts, READMEs) come first and are sent again with the file tool.
2. **Run and confirmed**: only what was executed in this session, with the command and its numbers (tests passed, a
   simulated session's trial count and duration). A result from an earlier session is not "run".
3. **Edited but not run**: everything else, with why it could not be run here. A lab script is "compiled, not run under
   PsychoPy". An online page that was changed but not pushed is "not deployed"; one that was pushed says what
   `online/check_pavlovia_deploy.py` printed.
4. **Left for the researcher**: the manual steps, each with the exact command or the exact place to click (run the
   script on the lab machine and what to look at; set a project's status in the Pavlovia dashboard; give a Prolific
   completion code), and the open decisions added in this session, copied from `DECISIONS.md` "還沒決定的".

Before answering, check that nothing is uncommitted and that `main` and the feature branch hold the same files
(the repository's git rule); if not, say so first. Do not add praise or a summary of the summary.
