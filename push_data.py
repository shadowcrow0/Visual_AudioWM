#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""push_data.py: after a session, put the participant data on GitHub, in the PRIVATE repository, and nowhere else.

    python push_data.py              commit every new or changed file of data/ and push it
    python push_data.py --dry-run    only list what would be sent
    python push_data.py --setup      one-time: make the private checkout this machine pushes through, and test the login

Run it with the same Python as the experiment; it needs nothing but the standard library and `git`.
Exit status: 0 = everything is on GitHub (or there was nothing new), 1 = not pushed (the data are still in data/, and
committed locally if it got that far; run it again), 2 = refused or not set up.

Where the data go depends on where this file sits:

  A. in a checkout of the private repository (shadowcrow0/Visual_AudioWM): the files of data/ are committed in that
     checkout and pushed to the branch it is on.
  B. in the public run bundle (shadowcrow0/VAWM_run, cloned or unzipped): data/ is ignored there on purpose, so the
     files are COPIED into a second, small checkout of the private repository and pushed from it. That checkout holds
     only data/ (sparse, without the stimuli) and is made on first use next to the bundle folder, as
     Visual_AudioWM_data/. To keep it somewhere else, write the path into data_repo_path.txt next to this file.

Why a script instead of three git commands in the guides:
- The bundle is PUBLIC. `git add data/` typed in the wrong folder would publish participant data. This script reads
  the remote of the repository it is about to commit to and refuses anything that is not Visual_AudioWM.
- It adds the data files by name, never `git add .`, so nothing else on the machine rides along (the mixed wavs in
  data/<id>_snr/ stay out: about 130 MB per session and rebuildable from the seeds logged in each row).
- A file that already exists on GitHub with other content (same participant id used again: <id>_simple_calib.json has
  no date in its name) is committed as a change and listed as CHANGED. Git keeps the earlier version; nothing is lost,
  but the list tells you it happened.
- No network at the end of a session must not cost data or hold the participant up: every git call has a time limit,
  and whatever could not be sent goes with the next run.

Not sent: folders, robot_* and BROWSERTEST_* (simulated participants), and file types other than those in KEEP.
"""
import filecmp
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PRIVATE = "visual_audiowm"                       # the only repository name this script will push to (compared in lower case)
PUBLIC = "vawm_run"
URL = os.environ.get("VAWM_DATA_URL", "https://github.com/shadowcrow0/Visual_AudioWM.git")
PATH_FILE = os.path.join(HERE, "data_repo_path.txt")
KEEP = (".csv", ".json", ".psydat", ".log", ".npy")
SKIP_PREFIX = ("robot_", "BROWSERTEST_")
NET_TIMEOUT = 180                                # seconds per git call that talks to GitHub
IDENT = ["-c", "user.name=VAWM experiment machine", "-c", "user.email=vawm-experiment@users.noreply.github.com"]


class Stop(Exception):
    def __init__(self, msg, code=1):
        super().__init__(msg)
        self.code = code


def git(repo, *args, timeout=60, check=True):
    """Run git in `repo`; return (exit status, combined output). check=True turns a failure into Stop."""
    try:
        p = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise Stop("git is not installed (or not on PATH). Install it once: Windows `winget install --id Git.Git -e`, "
                   "Debian/Ubuntu `sudo apt install git`, Arch `sudo pacman -S git`, macOS `xcode-select --install`.", 2)
    except subprocess.TimeoutExpired:
        raise Stop(f"`git {' '.join(args[:2])}` did not finish within {timeout} s (no network, or a login window is waiting).")
    out = (p.stdout + p.stderr).strip()
    if check and p.returncode:
        raise Stop(f"`git {' '.join(args)}` failed:\n{out}")
    return p.returncode, out


def repo_name(url):
    """'https://github.com/shadowcrow0/Visual_AudioWM.git' or 'git@github.com:shadowcrow0/Visual_AudioWM' -> 'visual_audiowm'."""
    tail = url.strip().rstrip("/").replace("\\", "/").split("/")[-1].split(":")[-1]
    return (tail[:-4] if tail.lower().endswith(".git") else tail).lower()


def checkout_of(path):
    """(top folder, origin url) of the git checkout that contains `path`, or (None, None)."""
    if not os.path.isdir(path):
        return None, None
    rc, top = git(path, "rev-parse", "--show-toplevel", check=False)
    if rc:
        return None, None
    rc, url = git(top, "remote", "get-url", "origin", check=False)
    return top, (url if not rc else "")


def must_be_private(repo):
    """The guard. Called immediately before anything is committed or pushed."""
    _, url = checkout_of(repo)
    name = repo_name(url or "")
    if name == PUBLIC:
        raise Stop(f"REFUSED: {repo} is a checkout of the public repository ({url}). Participant data never go there.", 2)
    if name != PRIVATE:
        raise Stop(f"REFUSED: {repo} pushes to {url or 'nowhere'}, which is not the private data repository (…/Visual_AudioWM).", 2)


def data_files():
    if not os.path.isdir(DATA):
        return []
    return sorted(f for f in os.listdir(DATA)
                  if os.path.isfile(os.path.join(DATA, f)) and f.lower().endswith(KEEP) and not f.startswith(SKIP_PREFIX) and not f.startswith("."))


def default_data_repo():
    """Next to the bundle folder: <parent of VAWM_run>/Visual_AudioWM_data. HERE is VAWM_run/Visual_AudioWM."""
    return os.path.join(os.path.dirname(os.path.dirname(HERE)), "Visual_AudioWM_data")


def data_repo_path():
    if os.path.exists(PATH_FILE):
        p = open(PATH_FILE, encoding="utf-8").read().strip()
        if p:
            return os.path.abspath(os.path.expanduser(p))
    return default_data_repo()


def make_data_repo(path):
    """A blobless, sparse clone of the private repository that checks out only data/ (and the few files at the top)."""
    if os.path.exists(path) and os.listdir(path):
        raise Stop(f"{path} exists but is not a checkout of the private repository. Move it away, or write another path into {PATH_FILE}.", 2)
    print(f"[push_data] first use on this machine: making the private data checkout in {path}")
    print(f"            (sign in to GitHub if a window or a prompt asks; the account needs write access to {URL})")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        p = subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", URL, path], timeout=900)
    except FileNotFoundError:
        raise Stop("git is not installed (or not on PATH).", 2)
    except subprocess.TimeoutExpired:
        raise Stop("the clone did not finish within 15 minutes.")
    if p.returncode:
        raise Stop("could not clone the private repository (no access with this login, or no network). Nothing was sent; "
                   "the data are still in data/.")
    git(path, "sparse-checkout", "set", "data")
    with open(PATH_FILE, "w", encoding="utf-8") as f:
        f.write(path + "\n")


def target():
    """(repository to commit in, mode). Mode 'A' = this file is inside the private checkout; 'B' = a separate data checkout."""
    top, url = checkout_of(HERE)
    if top and repo_name(url) == PRIVATE:
        return top, "A"
    path = data_repo_path()
    t, _ = checkout_of(path)
    if t is None or os.path.normcase(os.path.abspath(t)) != os.path.normcase(os.path.abspath(path)):
        make_data_repo(path)
    return path, "B"


def rel_data(repo, mode):
    """Where the data folder is inside the repository we commit to, with forward slashes."""
    return os.path.relpath(DATA, repo).replace(os.sep, "/") if mode == "A" else "data"


def stage(repo, mode, files, dry):
    """Copy (mode B) and `git add` the data files; return (new, changed) names relative to data/."""
    rd = rel_data(repo, mode)
    new, changed = [], []
    for f in files:
        src = os.path.join(DATA, f)
        dst = os.path.join(repo, rd, f)
        rel = f"{rd}/{f}"
        if mode == "B":
            if os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False):
                continue
            (changed if os.path.exists(dst) else new).append(f)
            if not dry:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
        else:
            _, st = git(repo, "status", "--porcelain", "--", rel)
            if not st:
                continue
            (new if st.startswith("??") or st.startswith("A") else changed).append(f)
        if not dry:
            git(repo, "add", "--", rel)
    return new, changed


def ahead(repo, branch):
    rc, n = git(repo, "rev-list", "--count", f"origin/{branch}..HEAD", check=False)
    return int(n) if not rc and n.isdigit() else -1


def foreign_commits(repo, branch, rd):
    """Unpushed commits that are NOT data commits of this script (subject 'data: …' and only files under data/).

    In a developer's checkout (mode A) a push sends everything that is unpushed. Half-finished code must not go to GitHub
    because a session ended, so with such commits present the data are committed and the push is left to the person.
    Earlier data commits that could not be pushed (no network) do not count: they are exactly what should go now.
    """
    rc, out = git(repo, "log", "--format=%H", f"origin/{branch}..HEAD", check=False)
    if rc:
        return []
    bad = []
    for h in out.split():
        _, subj = git(repo, "show", "-s", "--format=%s", h)
        _, names = git(repo, "show", "--format=", "--name-only", h)
        if not subj.startswith("data: ") or any(not n.startswith(rd + "/") for n in names.splitlines() if n):
            bad.append(f"{h[:7]} {subj}")
    return bad


def push(repo, branch):
    """Push; if GitHub has commits this checkout lacks, bring them in first (data files are new files: no conflict) and retry."""
    rc, out = git(repo, "push", "origin", f"HEAD:{branch}", timeout=NET_TIMEOUT, check=False)
    if not rc:
        return
    if "fetch first" not in out and "non-fast-forward" not in out and "rejected" not in out:
        raise Stop(f"the push was not accepted:\n{out}")
    rc, out = git(repo, "pull", "--rebase", "--autostash", "origin", branch, timeout=NET_TIMEOUT, check=False)
    if rc:
        git(repo, "rebase", "--abort", check=False)
        raise Stop(f"GitHub has newer commits and they could not be combined with the local ones automatically:\n{out}")
    git(repo, "push", "origin", f"HEAD:{branch}", timeout=NET_TIMEOUT)


def main(argv):
    dry = "--dry-run" in argv
    repo, mode = target()
    must_be_private(repo)
    _, url = checkout_of(repo)
    _, branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise Stop(f"{repo} is not on a branch (detached HEAD); check out a branch first.", 2)
    if "--setup" in argv:
        git(repo, "ls-remote", "--exit-code", "origin", branch, timeout=NET_TIMEOUT)
        rc, out = git(repo, "push", "--dry-run", "origin", f"HEAD:{branch}", timeout=NET_TIMEOUT, check=False)
        print(f"[push_data] set up: data go to {url} (branch {branch}) through {repo}")
        print("            login: " + ("accepted for pushing" if not rc else "NOT accepted for pushing:\n" + out))
        return 0 if not rc else 1

    files = data_files()
    new, changed = stage(repo, mode, files, dry)
    if dry:
        print(f"[push_data] dry run: {len(new)} new, {len(changed)} changed, of {len(files)} data files; target {url} ({branch})")
        for f in new: print("   new      " + f)
        for f in changed: print("   CHANGED  " + f)
        return 0
    if new or changed:
        must_be_private(repo)
        ids = sorted({f.split("_")[0] for f in new + changed})
        msg = f"data: {', '.join(ids[:6])}{' …' if len(ids) > 6 else ''} ({len(new)} new, {len(changed)} changed) {time.strftime('%Y-%m-%d %H:%M')}"
        rc, _ = git(repo, "config", "user.email", check=False)
        git(repo, *([] if not rc else IDENT), "commit", "-q", "-m", msg, "--", *[f"{rel_data(repo, mode)}/{f}" for f in new + changed])
    waiting = ahead(repo, branch)
    others = foreign_commits(repo, branch, rel_data(repo, mode))
    if others and waiting != 0:
        raise Stop("the data are committed, but this checkout also has unpushed commits that are not data:\n   " + "\n   ".join(others[:8])
                   + "\nThey would be pushed along. Push the checkout yourself when they are ready:  git push", 1)
    if not (new or changed) and waiting == 0:
        print(f"[push_data] nothing new: all {len(files)} data files are already on GitHub ({url}, {branch}).")
        return 0
    push(repo, branch)
    _, head = git(repo, "rev-parse", "--short", "HEAD")
    print(f"[push_data] pushed to {url} ({branch}), commit {head}: {len(new)} new, {len(changed)} changed.")
    for f in new: print("   new      " + f)
    for f in changed: print("   CHANGED  " + f + "   (the earlier version stays in the git history)")
    if ahead(repo, branch) != 0:
        raise Stop("pushed, but the checkout still shows commits that are not on GitHub; run `python push_data.py` again.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Stop as e:
        print(f"[push_data] {e}")
        if e.code == 1:
            print("[push_data] NOT pushed. Nothing is lost: the files are still in data/. Run  python push_data.py  again when the network or the login works.")
        sys.exit(e.code)
