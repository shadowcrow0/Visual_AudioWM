"""push_data.py: data go to the private repository, by name, and never to the public one.

Everything runs against throw-away local repositories whose folder names stand in for the GitHub ones
(…/Visual_AudioWM.git = private, …/VAWM_run.git = public); no network, no login.
"""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import push_data as P  # noqa: E402

ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")


def g(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=ENV, check=True).stdout.strip()


def write(path, text="x\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def bare(tmp, name, files):
    """A bare 'GitHub' repository <tmp>/remote/<name>.git with one commit holding `files`."""
    seed = tmp / "seed" / name
    os.makedirs(seed)
    g(seed, "init", "-q", "-b", "main")
    for rel, text in files.items():
        write(str(seed / rel), text)
    g(seed, "add", "-A"); g(seed, "commit", "-q", "-m", "first")
    remote = tmp / "remote" / (name + ".git")
    os.makedirs(remote.parent, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True, capture_output=True)
    return remote


def remote_files(remote, folder="data"):
    out = g(remote, "ls-tree", "-r", "--name-only", "main")
    return sorted(n for n in out.splitlines() if n.startswith(folder + "/"))


@pytest.fixture
def private(tmp_path, monkeypatch):
    """Mode A: this script sits in a checkout of the private repository."""
    remote = bare(tmp_path, "Visual_AudioWM", {"data/old_simple_main.csv": "old\n", "SFT_WM_nochange_EN.py": "code\n", ".gitignore": "*_snr/\n"})
    work = tmp_path / "work" / "Visual_AudioWM"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True, capture_output=True)
    for k, v in (("user.name", "t"), ("user.email", "t@example.invalid")):
        g(work, "config", k, v)
    monkeypatch.setattr(P, "HERE", str(work)); monkeypatch.setattr(P, "DATA", str(work / "data"))
    monkeypatch.setattr(P, "PATH_FILE", str(work / "data_repo_path.txt")); monkeypatch.setattr(P, "URL", str(remote))
    return remote, work


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Mode B: this script sits in a clone of the public bundle; the private repository is somewhere else."""
    priv = bare(tmp_path, "Visual_AudioWM", {"data/old_simple_main.csv": "old\n", "stimuli/big.wav": "wav\n", "SFT_WM_nochange_EN.py": "code\n"})
    pub = bare(tmp_path, "VAWM_run", {"Visual_AudioWM/push_data.py": "#\n", "Visual_AudioWM/data/.keep": "", ".gitignore": "Visual_AudioWM/data/*\n!Visual_AudioWM/data/.keep\n"})
    work = tmp_path / "work" / "VAWM_run"
    subprocess.run(["git", "clone", "-q", str(pub), str(work)], check=True, capture_output=True)
    here = work / "Visual_AudioWM"
    monkeypatch.setattr(P, "HERE", str(here)); monkeypatch.setattr(P, "DATA", str(here / "data"))
    monkeypatch.setattr(P, "PATH_FILE", str(here / "data_repo_path.txt")); monkeypatch.setattr(P, "URL", str(priv))
    return priv, pub, work


def test_repo_name():
    assert P.repo_name("https://github.com/shadowcrow0/Visual_AudioWM.git") == "visual_audiowm"
    assert P.repo_name("git@github.com:shadowcrow0/Visual_AudioWM") == "visual_audiowm"
    assert P.repo_name("https://github.com/shadowcrow0/vawm_run/") == "vawm_run"
    assert P.repo_name("") == ""


def test_private_checkout_pushes_only_named_data_files(private):
    remote, work = private
    write(str(work / "data" / "P01_simple_main.csv")); write(str(work / "data" / "P01_SFT_WM_2026-12-02.psydat"))
    write(str(work / "data" / "robot_simple_main.csv")); write(str(work / "data" / "P01_snr" / "1_T01_b3.wav"))
    write(str(work / "data" / "notes.txt")); write(str(work / "scratch.py"))
    assert P.main([]) == 0
    assert remote_files(remote) == ["data/P01_SFT_WM_2026-12-02.psydat", "data/P01_simple_main.csv", "data/old_simple_main.csv"]
    assert "scratch.py" not in g(remote, "ls-tree", "-r", "--name-only", "main")
    assert g(remote, "log", "-1", "--format=%s", "main").startswith("data: P01 (2 new, 0 changed)")
    assert P.main([]) == 0                                              # second run: nothing to do, nothing breaks
    assert g(remote, "rev-list", "--count", "main") == "2"


def test_changed_file_is_committed_and_the_old_version_stays_in_history(private, capsys):
    remote, work = private
    write(str(work / "data" / "old_simple_main.csv"), "second session, same id\n")
    assert P.main([]) == 0
    assert "CHANGED  old_simple_main.csv" in capsys.readouterr().out
    assert g(remote, "show", "main:data/old_simple_main.csv") == "second session, same id"
    assert g(remote, "show", "main~1:data/old_simple_main.csv") == "old"


def test_dry_run_changes_nothing(private, capsys):
    remote, work = private
    write(str(work / "data" / "P02_simple_main.csv"))
    assert P.main(["--dry-run"]) == 0
    assert "new      P02_simple_main.csv" in capsys.readouterr().out
    assert g(remote, "rev-list", "--count", "main") == "1" and g(work, "status", "--porcelain") == "?? data/P02_simple_main.csv"


def test_unpushed_code_commits_are_not_pushed_along(private):
    remote, work = private
    write(str(work / "SFT_WM_nochange_EN.py"), "half-finished\n"); g(work, "commit", "-q", "-am", "wip: not ready")
    write(str(work / "data" / "P03_simple_main.csv"))
    with pytest.raises(P.Stop) as e:
        P.main([])
    assert e.value.code == 1 and "wip: not ready" in str(e.value)
    assert g(remote, "rev-list", "--count", "main") == "1"                # nothing reached the remote
    assert g(work, "log", "-1", "--format=%s").startswith("data: P03")     # but the data are committed


def test_data_that_could_not_be_pushed_go_with_the_next_run(private):
    remote, work = private
    write(str(work / "data" / "P04_simple_main.csv"))
    g(work, "remote", "set-url", "--push", "origin", str(remote) + "_unreachable")      # "no network": the push fails
    with pytest.raises(P.Stop) as e:
        P.main([])
    assert e.value.code == 1 and remote_files(remote) == ["data/old_simple_main.csv"]
    g(work, "remote", "set-url", "--push", "origin", str(remote))
    assert P.main([]) == 0
    assert "data/P04_simple_main.csv" in remote_files(remote)


def test_newer_commits_on_github_are_brought_in_first(private, tmp_path):
    remote, work = private
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True, capture_output=True)
    write(str(other / "data" / "P05_simple_main.csv")); g(other, "add", "-A"); g(other, "commit", "-q", "-m", "data: P05"); g(other, "push", "-q", "origin", "main")
    write(str(work / "data" / "P06_simple_main.csv"))
    assert P.main([]) == 0
    assert {"data/P05_simple_main.csv", "data/P06_simple_main.csv"} <= set(remote_files(remote))


def test_bundle_copies_into_a_separate_private_checkout(bundle):
    priv, pub, work = bundle
    write(str(work / "Visual_AudioWM" / "data" / "P07_simple_main.csv")); write(str(work / "Visual_AudioWM" / "data" / "P07_snr" / "x.wav"))
    assert P.main([]) == 0
    data_repo = work.parent / "Visual_AudioWM_data"
    assert remote_files(priv) == ["data/P07_simple_main.csv", "data/old_simple_main.csv"]
    assert open(P.PATH_FILE).read().strip() == str(data_repo)
    assert not (data_repo / "stimuli").exists()                           # sparse: only data/ is checked out
    assert g(pub, "rev-list", "--count", "main") == "1"                   # the public repository was not touched
    assert g(work, "status", "--porcelain", "--", "Visual_AudioWM/data") == ""   # and the bundle still ignores data/
    write(str(work / "Visual_AudioWM" / "data" / "P08_simple_main.csv"))
    assert P.main([]) == 0 and "data/P08_simple_main.csv" in remote_files(priv)


def test_public_repository_is_refused(bundle):
    priv, pub, work = bundle
    write(str(work / "Visual_AudioWM" / "data" / "P09_simple_main.csv"))
    write(P.PATH_FILE, str(work) + "\n")                                  # someone points the data checkout at the public clone
    with pytest.raises(P.Stop) as e:
        P.main([])
    assert e.value.code == 2 and "REFUSED" in str(e.value)
    assert g(pub, "rev-list", "--count", "main") == "1" and g(work, "log", "--oneline").count("\n") == 0
    with pytest.raises(P.Stop):
        P.must_be_private(str(work))
