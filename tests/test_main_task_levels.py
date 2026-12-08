"""The colour level and sound level of a main-task probe (A = studied, H / L = that foil) come from the lab's COND table,
not from the letters of cond_name: the labels are not one rule (DECISIONS 37)."""
import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analyze"))
import _common as C  # noqa: E402

TABLE = C.lab_cond_table()
LEV = lambda key: key[7] if key[7] in "HL" else "A"   # noqa: E731   the expression the lab program writes col_level / snd_level with


def test_cond_table_levels_and_the_two_letter_orders():
    assert sorted(TABLE) == list(range(18))
    seen = {}
    for cond, (name, col_key, snd_key) in TABLE.items():
        assert col_key.startswith(f"color{cond % 2 + 1}_") and snd_key.startswith(f"audio{cond % 2 + 1}_")       # even = item 1, odd = item 2
        col, snd = LEV(col_key), LEV(snd_key)
        assert (col_key.split("_", 1)[1], snd_key.split("_", 1)[1]) == ({"A": "target", "H": "H", "L": "L"}[col], {"A": "target_file", "H": "H_file", "L": "L_file"}[snd])
        seen.setdefault((col, snd), set()).add(name)
    # written (colour level, sound level) -> the lab's label
    assert seen == {("A", "A"): {"AA"}, ("A", "H"): {"HA"}, ("A", "L"): {"LA"}, ("H", "A"): {"AH"}, ("L", "A"): {"AL"},
                    ("H", "H"): {"HH"}, ("L", "H"): {"LH"}, ("H", "L"): {"HL"}, ("L", "L"): {"LL"}}
    # i.e. sound letter first where one thing differs, colour letter first where both differ


def test_the_lab_program_writes_the_levels_with_that_expression():
    src = open(os.path.join(ROOT, "SFT_WM_nochange_EN.py"), encoding="utf-8").read()
    assert 'col_level=(col_key[7] if col_key[7] in "HL" else "A"), snd_level=(snd_key[7] if snd_key[7] in "HL" else "A")' in src
    ast.parse(src)


def test_levels_of_a_real_session_and_the_groups_the_summary_uses():
    pd = pytest.importorskip("pandas")
    f = os.path.join(ROOT, "data", "EN01_s002_2026-11-24_08h49.32_simple_main.csv")
    _, m = C.load_main(f)
    dbl = m[(m.col_level != "A") & (m.snd_level != "A")]
    assert set(dbl[dbl.snd_level == "H"].cond_name) == {"HH", "LH"} and set(dbl[dbl.snd_level == "L"].cond_name) == {"HL", "LL"}
    assert set(dbl[dbl.col_level == "H"].cond_name) == {"HH", "HL"} and set(dbl[dbl.col_level == "L"].cond_name) == {"LH", "LL"}
    assert set(m[(m.col_level == "A") & (m.snd_level == "H")].cond_name) == {"HA"} and set(m[(m.col_level == "H") & (m.snd_level == "A")].cond_name) == {"AH"}
    # a file whose own columns disagree with the table is refused
    bad = pd.read_csv(f); bad = bad[bad.block >= 1].copy()
    bad["snd_level"] = "A"
    with pytest.raises(SystemExit, match="disagrees"):
        C.probe_levels(bad)
