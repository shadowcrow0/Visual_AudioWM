"""The practice bench (practice/practice.py): the bank is well formed, no exercise is already solved in the untouched
file, every exercise CAN be solved (reference edits in practice/_reference/solutions.py) and its check then passes,
and the guards notice the four things an exercise must never do. Standard library + pytest; no session is run."""
import importlib
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = "SFT_WM_nochange_EN.py"


@pytest.fixture()
def P(tmp_path, monkeypatch):
    monkeypatch.setenv("PRACTICE_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("PRACTICE_PROGRESS", str(tmp_path / "progress.json"))
    monkeypatch.syspath_prepend(os.path.join(ROOT, "practice"))
    monkeypatch.syspath_prepend(os.path.join(ROOT, "practice", "_reference"))
    sys.modules.pop("practice", None)
    mod = importlib.import_module("practice")
    bank, pr = mod.load_bank(), mod.load_progress()
    mod.ensure_copies(bank, pr)
    mod.bank, mod.pr = bank, pr
    yield mod
    sys.modules.pop("practice", None)


def write(P, text):
    with open(P.copy_of(LAB), "w", encoding="utf-8") as f:
        f.write(text)


def test_bank_is_well_formed(P):
    ids = [e["id"] for e in P.bank["exercises"]]
    assert len(ids) == len(set(ids)) >= 20
    for e in P.bank["exercises"]:
        assert e["criterion"] in P.CRITERIA and e["level"] in P.LEVELS and e["file"] in P.bank["files"]
        assert e["title"] and e["why"] and e["task"] and e["hint"] and e["minutes"] <= 45
        assert e["checks"] and all(c["type"] in P.CHECKS for c in e["checks"])
        assert all(n in ids and ids.index(n) < ids.index(e["id"]) for n in e["needs"]), e["id"]     # needs point backwards: no cycles


def test_the_untouched_file_solves_nothing_and_trips_no_guard(P):
    code = P.Code(P.copy_of(LAB))
    assert P.guards(LAB, code, P.pr) == []
    st = P.status_of(P.bank, P.pr)
    assert [i for i, v in st.items() if v == "done"] == []
    first = P.next_exercise(P.bank, st)
    assert first["level"] == 1 and first["needs"] == []


def test_every_exercise_can_be_solved_and_its_check_then_passes(P):
    import solutions as S
    by = {e["id"]: e for e in P.bank["exercises"]}
    auto = [e["id"] for e in P.bank["exercises"] if not any(c["type"] == "manual" for c in e["checks"])]
    assert sorted(S.ORDER) == sorted(auto)                                   # a reference edit for every checked exercise
    solved = []
    for i in S.ORDER:
        src = P.read(P.copy_of(LAB))
        assert not all(ok for ok, _ in P.run_checks(by[i], P.Code(P.copy_of(LAB)))), i + " passes before it is done"
        write(P, getattr(S, i)(src))
        code = P.Code(P.copy_of(LAB))
        assert code.error is None and P.guards(LAB, code, P.pr) == [], i
        assert [m for ok, m in P.run_checks(by[i], code) if not ok] == [], i
        solved.append(i)
        assert [j for j in solved if not all(ok for ok, _ in P.run_checks(by[j], code))] == [], i + " breaks an earlier one"
    st = P.status_of(P.bank, P.pr)
    assert all(st[i] == "done" for i in auto)
    compile(P.read(P.copy_of(LAB)), LAB, "exec")


@pytest.mark.parametrize("old, new, word", [
    ("N_BLOCKS = 6\n", "N_BLOCKS = 5\n", "N_BLOCKS"),                                    # a setting's value
    ("RESP_WINDOW = 3.0\n", "", "RESP_WINDOW"),                                           # a name the online build reads
    ("Feedback is shown during practice only.", "You get feedback in the practice only.", "畫面上的字"),   # a text the participant reads
    ("def set_probes():\n", "def set_probes(:\n", "語法錯誤"),                               # does not parse
])
def test_guards_notice_what_an_exercise_must_never_do(P, old, new, word):
    src = P.read(P.copy_of(LAB))
    assert src.count(old) == 1
    write(P, src.replace(old, new))
    problems = P.guards(LAB, P.Code(P.copy_of(LAB)), P.pr)
    assert problems and any(word in p for p in problems), problems
    assert P.status_of(P.bank, P.pr)["S01"] != "done"


def test_guard_allows_new_text_and_new_settings(P):
    src = P.read(P.copy_of(LAB))
    write(P, src.replace("RESP_WINDOW = 3.0\n", "RESP_WINDOW = 3.0\nFIX_DUR = 0.3\nNOTE = 'a new long string that was not in the original file'\n"))
    assert P.guards(LAB, P.Code(P.copy_of(LAB)), P.pr) == []


def test_command_line_never_writes_the_experiment_file(tmp_path):
    env = dict(os.environ, PRACTICE_WORK=str(tmp_path / "work"), PRACTICE_PROGRESS=str(tmp_path / "progress.json"))
    before = open(os.path.join(ROOT, LAB), encoding="utf-8").read()

    def run(*a):
        return subprocess.run([sys.executable, os.path.join(ROOT, "practice", "practice.py"), *a], env=env,
                              capture_output=True, text=True, encoding="utf-8")
    r = run("list", "--criterion", "C")
    assert r.returncode == 0 and "S10" in r.stdout and "S01" not in r.stdout
    assert "FIX_DUR" in run("show", "S10").stdout
    r = run("check", "S01")
    assert r.returncode == 1 and "舊檔名" in r.stdout
    assert "行數" in run("score").stdout and "還沒有改動" in run("diff").stdout
    assert run("reset", LAB, "--yes").returncode == 0
    assert before == open(os.path.join(ROOT, LAB), encoding="utf-8").read()
