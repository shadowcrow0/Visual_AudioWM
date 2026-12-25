#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Practice bench: small exercises on a COPY of the experiment programs, searched by the readability criteria.

    python practice/practice.py                 where you are, and the next exercise
    python practice/practice.py list            every exercise        (filters: --criterion C --skill 函式 --level 2 --todo)
    python practice/practice.py search 註解      exercises whose text contains a word
    python practice/practice.py show S10        one exercise in full   (--hint for the second, more direct hint)
    python practice/practice.py check S10       check your edit; a pass is recorded
    python practice/practice.py score           countable numbers of the copy, before and now
    python practice/practice.py diff            what you changed so far (against the untouched original)
    python practice/practice.py run             run the copy with the robot (no window, a few minutes; needs the fit packages)
    python practice/practice.py page            rewrite practice/index.html (the same list as a page)
    python practice/practice.py reset FILE --yes   throw your copy of FILE away and start again from the original

You edit the files in practice/work/ ONLY. The experiment's own files are never touched by this tool, so nothing you
do here can change a session. Standard library only: it runs with any Python 3.8+, PsychoPy's included.
Texts shown to you are in Chinese; names from the code stay as they are."""
import argparse
import ast
import collections
import datetime
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.environ.get("PRACTICE_WORK") or os.path.join(HERE, "work")                 # the two overrides are for the tests
BANK = os.path.join(HERE, "exercises.json")
PROGRESS = os.environ.get("PRACTICE_PROGRESS") or os.path.join(HERE, "progress.json")
TEMPLATE = os.path.join(HERE, "page_template.html")
PAGE = os.path.join(HERE, "index.html")

CRITERIA = collections.OrderedDict([
    ("A", "找得到東西"), ("B", "對得上 Builder 的想法"), ("C", "改數字安不安全"), ("D", "每一塊多大"),
    ("E", "命名"), ("F", "註解"), ("G", "殘留與重複")])
LEVELS = {1: "熱身", 2: "小改", 3: "拆開重組", 4: "物件"}

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------- files and progress
def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_bank():
    bank = json.loads(read(BANK))
    for i, ex in enumerate(bank["exercises"]):
        ex.setdefault("order", i)
        ex.setdefault("needs", [])
    return bank


def load_progress():
    if os.path.exists(PROGRESS):
        return json.loads(read(PROGRESS))
    return {"done": {}, "attempts": {}, "copied_from": {}}


def save_progress(pr):
    with open(PROGRESS, "w", encoding="utf-8") as f:
        json.dump(pr, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def original(name):
    return os.path.join(ROOT, name)


def copy_of(name):
    return os.path.join(WORK, name)


def ensure_copies(bank, pr):
    """Make the practice copy of every file the bank uses, once. The original's checksum at that moment is recorded,
    so a later change of the original can be reported instead of silently compared against."""
    os.makedirs(WORK, exist_ok=True)
    made = []
    for name in bank["files"]:
        if not os.path.exists(copy_of(name)):
            shutil.copyfile(original(name), copy_of(name))
            pr["copied_from"][name] = sha(read(original(name)))
            made.append(name)
    if made:
        save_progress(pr)
    return made


# ---------------------------------------------------------------------------------------------- reading the code
class Code:
    def __init__(self, path):
        self.path = path
        self.src = read(path)
        self.lines = self.src.split("\n")
        self.error = None
        try:
            self.tree = ast.parse(self.src)
        except SyntaxError as e:
            self.tree, self.error = None, e

    def functions(self, name, which="all"):
        found = sorted((n for n in ast.walk(self.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name),
                       key=lambda n: n.lineno)
        if which == "first":
            return found[:1]
        if which == "last":
            return found[-1:]
        return found

    def text(self, node):
        return ast.get_source_segment(self.src, node) or ""

    def docstrings(self):
        ids = set()
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
                first = n.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    ids.add(id(first.value))
        return ids

    def outside_functions(self):
        """Every node that is not inside a function or class body (module level, including inside if / for there)."""
        out, stack = [], list(self.tree.body)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            out.append(n)
            stack.extend(ast.iter_child_nodes(n))
        return out


def target_names(node):
    names = []
    for t in node.targets:
        for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
            names.append(e.id if isinstance(e, ast.Name) else None)
    return names


def settings(code):
    """{(names, occurrence): value} for every assignment outside functions whose targets are all ALL-CAPS names."""
    seen, out = collections.Counter(), {}
    assigns = sorted((n for n in code.outside_functions() if isinstance(n, ast.Assign)), key=lambda n: n.lineno)
    for n in assigns:
        names = target_names(n)
        if names and all(x and x.upper() == x and len(x) > 1 for x in names):
            key = ", ".join(names)
            out[(key, seen[key])] = ast.dump(n.value)
            seen[key] += 1
    return out


def long_strings(code, min_len=25):
    doc = code.docstrings()
    return sorted(n.value for n in ast.walk(code.tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) >= min_len and id(n) not in doc)


def names_the_online_build_reads(lab_file):
    """The names another program reads out of the lab script by name (they must keep their names)."""
    if lab_file != "SFT_WM_nochange_EN.py":
        return []
    gen = os.path.join(ROOT, "online", "make_sft_calib_stimuli.py")
    if not os.path.exists(gen):
        return []
    for n in ast.walk(ast.parse(read(gen))):
        if isinstance(n, ast.Assign) and target_names(n) == ["WANTED"]:
            return [e.value for e in n.value.elts if isinstance(e, ast.Constant)]
    return []


# ---------------------------------------------------------------------------------------------- the checks
def where(code, nodes):
    return "、".join("第 {} 行".format(n.lineno) for n in nodes[:6]) + ("…" if len(nodes) > 6 else "")


def scope(code, c):
    """The functions a check looks into, or None when the function is missing."""
    fns = code.functions(c["function"], c.get("which", "all"))
    return fns or None


def chk_text_absent(code, c):
    hits = [i + 1 for i, line in enumerate(code.lines) if re.search(c["pattern"], line)]
    if c.get("multiline"):
        hits = [code.src[:m.start()].count("\n") + 1 for m in re.finditer(c["pattern"], code.src, re.M)]
    return (not hits), "還找得到「{}」：{}".format(c.get("say", c["pattern"]), "、".join("第 {} 行".format(h) for h in hits[:6]))


def chk_text_present(code, c):
    ok = re.search(c["pattern"], code.src, re.M) is not None
    return ok, "還沒有看到：{}".format(c.get("say", c["pattern"]))


def chk_text_count_max(code, c):
    hits = [code.src[:m.start()].count("\n") + 1 for m in re.finditer(c["pattern"], code.src, re.M)]
    return len(hits) <= c["max"], "「{}」還出現 {} 次（要 ≤ {}）：{}".format(
        c.get("say", c["pattern"]), len(hits), c["max"], "、".join("第 {} 行".format(h) for h in hits[:6]))


def chk_constant_defined(code, c):
    for n in code.tree.body:
        if isinstance(n, ast.Assign) and c["name"] in target_names(n):
            if "value_text" in c and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and code.text(n.value) != c["value_text"]:
                return False, "`{}` 的值是 {}，應該和原本一樣是 {}".format(c["name"], code.text(n.value), c["value_text"])
            return True, ""
    inside = [n for n in ast.walk(code.tree) if isinstance(n, ast.Assign) and c["name"] in target_names(n)]
    if inside:
        return False, "`{}` 定義在第 {} 行，但那裡在某個 if 或函式裡面；請放在檔案最外層（和 `N_BLOCKS` 那些設定放在一起），兩種模式才都讀得到".format(c["name"], inside[0].lineno)
    return False, "還沒有定義 `{}`（放在檔案上方的設定區，最外層）".format(c["name"])


def chk_name_read(code, c):
    roots = [code.tree]
    if "function" in c:
        roots = scope(code, c)
        if roots is None:
            return False, "找不到函式 `{}`".format(c["function"])
    n = sum(1 for r in roots for x in ast.walk(r) if isinstance(x, ast.Name) and x.id == c["name"] and isinstance(x.ctx, ast.Load))
    place = "在 `{}` 裡".format(c["function"]) if "function" in c else "在整個檔案裡"
    return n >= c.get("min", 1), "`{}` {}被用到 {} 次（要 ≥ {}）".format(c["name"], place, n, c.get("min", 1))


def chk_no_literal(code, c):
    fns = scope(code, c)
    if fns is None:
        return False, "找不到函式 `{}`".format(c["function"])
    bad = [x for f in fns for x in ast.walk(f)
           if isinstance(x, ast.Constant) and isinstance(x.value, (int, float)) and not isinstance(x.value, bool) and code.text(x) in c["values"]]
    return (not bad), "`{}` 裡還有直接寫的數字 {}：{}".format(c["function"], " / ".join(c["values"]), where(code, bad))


def chk_function_defined(code, c):
    fns = code.functions(c["name"])
    if not fns:
        return False, "還沒有函式 `{}`".format(c["name"])
    calls = [x for x in ast.walk(code.tree) if isinstance(x, ast.Call) and
             ((isinstance(x.func, ast.Name) and x.func.id == c["name"]) or (isinstance(x.func, ast.Attribute) and x.func.attr == c["name"]))]
    need = c.get("min_calls", 1)
    return len(calls) >= need, "`{}` 定義了，但只被呼叫 {} 次（要 ≥ {}）".format(c["name"], len(calls), need)


def chk_function_max_lines(code, c):
    fns = scope(code, dict(c, function=c["name"]))
    if fns is None:
        return False, "找不到函式 `{}`".format(c["name"])
    n = max(f.end_lineno - f.lineno + 1 for f in fns)
    return n <= c["max"], "`{}` 現在 {} 行（要 ≤ {}）".format(c["name"], n, c["max"])


def chk_has_loop(code, c):
    fns = scope(code, c)
    if fns is None:
        return False, "找不到函式 `{}`".format(c["function"])
    ok = all(any(isinstance(x, ast.For) for x in ast.walk(f)) for f in fns)
    return ok, "`{}` 裡還沒有 for 迴圈".format(c["function"])


def chk_max_calls_in_function(code, c):
    fns = scope(code, c)
    if fns is None:
        return False, "找不到函式 `{}`".format(c["function"])
    n = max(sum(1 for x in ast.walk(f) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == c["callee"]) for f in fns)
    return n <= c["max"], "`{}` 裡 `{}(...)` 還寫了 {} 次（要 ≤ {}）".format(c["function"], c["callee"], n, c["max"])


def chk_class_defined(code, c):
    cls = [n for n in ast.walk(code.tree) if isinstance(n, ast.ClassDef) and n.name == c["name"]]
    if not cls:
        return False, "還沒有類別 `{}`".format(c["name"])
    have = {m.name for m in cls[0].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
    missing = [m for m in c.get("methods", []) if m not in have]
    return (not missing), "類別 `{}` 還缺這些方法：{}".format(c["name"], "、".join(missing))


def chk_docstring(code, c):
    fns = scope(code, c)
    if fns is None:
        return False, "找不到函式 `{}`".format(c["function"])
    for f in fns:
        d = ast.get_docstring(f) or ""
        if len(d) < c.get("min_len", 20):
            return False, "`{}`（第 {} 行）還沒有說明文字（def 的下一行用三個引號寫一兩句：它做什麼、回傳什麼）".format(c["function"], f.lineno)
        if "pattern" in c and not re.search(c["pattern"], d):
            return False, "`{}` 的說明文字裡還沒有：{}".format(c["function"], c.get("say", c["pattern"]))
        if "not_pattern" in c and re.search(c["not_pattern"], d):
            return False, "`{}` 的說明文字裡還有：{}".format(c["function"], c.get("say", c["not_pattern"]))
    return True, ""


def chk_arg_names_exclude(code, c):
    fns = scope(code, c)
    if fns is None:
        return False, "找不到函式 `{}`".format(c["function"])
    bad = [(f.lineno, a.arg) for f in fns for a in f.args.args if a.arg in c["names"]]
    return (not bad), "`{}` 的參數還叫 {}：{}".format(c["function"], " / ".join(sorted({b[1] for b in bad})), "、".join("第 {} 行".format(b[0]) for b in bad))


def chk_line_max_length(code, c):
    lo, hi = 1, len(code.lines)
    if "function" in c:
        fns = scope(code, c)
        if fns is None:
            return False, "找不到函式 `{}`".format(c["function"])
        lo, hi = fns[0].lineno, fns[0].end_lineno
    bad = [i for i in range(lo, hi + 1) if len(code.lines[i - 1]) > c["max"]]
    return (not bad), "還有超過 {} 個字元的行：{}".format(c["max"], "、".join("第 {} 行（{} 字元）".format(i, len(code.lines[i - 1])) for i in bad[:5]))


def chk_manual(code, c):
    return False, "這一題沒有自動檢查。做完後用 `python practice/practice.py done <題號>` 自己記上。"


CHECKS = {k[4:]: v for k, v in list(globals().items()) if k.startswith("chk_")}


def guards(name, code, pr):
    """What must hold after ANY exercise: the file still compiles, the settings have their values, the participant
    reads the same words, and the names another program reads are still there. Returns a list of failures."""
    if code.error is not None:
        e = code.error
        return ["程式現在有語法錯誤，Python 讀不進去：第 {} 行，{}\n      {}".format(e.lineno, e.msg, (e.text or "").rstrip())]
    out = []
    orig = Code(original(name))
    if pr.get("copied_from", {}).get(name) not in (None, sha(orig.src)):
        out.append("注意：原始的 `{}` 在你複製之後被改過了；下面的比較是對現在的原始檔。".format(name))
    before, now = settings(orig), settings(code)
    for key, val in before.items():
        if key not in now:
            out.append("設定 `{}` 不見了（或被搬進函式裡）。練習只改寫法，設定要留著。".format(key[0]))
        elif now[key] != val:
            out.append("設定 `{}` 的值和原本不一樣了。練習不改實驗的數字，請改回來。".format(key[0]))
    gone = list((collections.Counter(long_strings(orig)) - collections.Counter(long_strings(code))).elements())
    if gone:                                   # a NEW long string (an error message, say) is fine; an original one must still be there, unchanged
        out.append("給受試者看的文字（或其他原本就有的長字串）被改掉或刪掉了。練習不改畫面上的字。\n      找不到原本的：{}".format(gone[0][:70] + "…"))
    have = {x for n in code.outside_functions() if isinstance(n, ast.Assign) for x in target_names(n) if x}
    lost = [x for x in names_the_online_build_reads(name) if x not in have]
    if lost:
        out.append("線上版的產生器會按名字讀這些設定，現在找不到：{}。名字要保留。".format("、".join(lost)))
    return out


def run_checks(ex, code):
    results = []
    for c in ex["checks"]:
        ok, msg = CHECKS[c["type"]](code, c)
        results.append((ok, msg))
    return results


def passes(ex, pr, cache):
    name = ex["file"]
    if name not in cache:
        code = Code(copy_of(name))
        cache[name] = (code, guards(name, code, pr))
    code, g = cache[name]
    if code.error is not None or any(not x.startswith("注意") for x in g):
        return False
    if any(c["type"] == "manual" for c in ex["checks"]):
        return ex["id"] in pr["done"]
    return all(ok for ok, _ in run_checks(ex, code))


# ---------------------------------------------------------------------------------------------- locating, metrics
def locate(ex, code):
    """The current line of the place an exercise is about (the copy moves as you edit it)."""
    w = ex.get("where") or {}
    if code.error is not None:
        return None
    if "function" in w:
        f = code.functions(w["function"], w.get("which", "first"))
        return (f[0].lineno, f[0].end_lineno) if f else None
    if "pattern" in w:
        for i, line in enumerate(code.lines, 1):
            if re.search(w["pattern"], line):
                return (i, i)
    return None


def metrics(code):
    comment_lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(code.src).readline):
        if tok.type == tokenize.COMMENT:
            comment_lines.add(tok.start[0])
    funcs = [n for n in ast.walk(code.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    longest = max(funcs, key=lambda n: n.end_lineno - n.lineno) if funcs else None
    caps = [(n.lineno, n.end_lineno) for n in ast.walk(code.tree) if isinstance(n, ast.Assign)
            and all(x and x.upper() == x for x in target_names(n))]
    bare = [n for n in ast.walk(code.tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
            and code.text(n) not in ("0", "1", "2") and not any(a <= n.lineno <= b for a, b in caps)]
    with_doc = sum(1 for f in funcs if ast.get_docstring(f))
    return collections.OrderedDict([
        ("行數", len(code.lines)),
        ("沒有名字的數字（不在全大寫設定裡，0/1/2 不算）", len(bare)),
        ("全大寫的設定名稱", len({x for n in ast.walk(code.tree) if isinstance(n, ast.Assign) for x in target_names(n) if x and x.upper() == x and len(x) > 2})),
        ("函式個數", len(funcs)),
        ("有說明文字的函式", with_doc),
        ("最長的函式（行）", (longest.end_lineno - longest.lineno + 1) if longest else 0),
        ("超過 120 字元的行", sum(1 for line in code.lines if len(line) > 120)),
        ("超過 160 字元的行", sum(1 for line in code.lines if len(line) > 160)),
        ("含 for 迴圈的函式", sum(1 for f in funcs if any(isinstance(x, ast.For) for x in ast.walk(f)))),
        ("類別個數", sum(1 for n in ast.walk(code.tree) if isinstance(n, ast.ClassDef))),
    ])


# ---------------------------------------------------------------------------------------------- printing
def tag(ex):
    return "[{}] {} {}｜{}｜第 {} 級 {}｜約 {} 分鐘".format(ex["id"], ex["criterion"], CRITERIA[ex["criterion"]], ex["skill"], ex["level"], LEVELS[ex["level"]], ex["minutes"])


def status_of(bank, pr):
    cache, out = {}, {}
    for ex in bank["exercises"]:
        if passes(ex, pr, cache):
            out[ex["id"]] = "done"
        elif all(n in out and out[n] == "done" for n in ex["needs"]):
            out[ex["id"]] = "open"
        else:
            out[ex["id"]] = "later"
    return out


def next_exercise(bank, st):
    todo = [ex for ex in bank["exercises"] if st[ex["id"]] == "open"]
    return min(todo, key=lambda ex: (ex["level"], ex["order"])) if todo else None


def print_exercise(ex, pr, hint2=False, answers=False):
    code = Code(copy_of(ex["file"]))
    loc = locate(ex, code)
    print("\n" + tag(ex))
    print("  " + ex["title"])
    print("  檔案：practice/work/{}{}".format(ex["file"], "" if not loc else "　第 {} 行".format(loc[0]) if loc[0] == loc[1] else "　第 {}–{} 行".format(*loc)))
    if ex["needs"]:
        print("  先做完：{}".format("、".join(ex["needs"])))
    for label, key in (("為什麼", "why"), ("要做的", "task"), ("學到的", "learn"), ("提示", "hint")):
        if ex.get(key):
            print("\n  {}：".format(label))
            for line in ex[key].split("\n"):
                print("    " + line)
    if hint2 and ex.get("hint2"):
        print("\n  更直接的提示：")
        for line in ex["hint2"].split("\n"):
            print("    " + line)
    elif ex.get("hint2"):
        print("\n  （卡住時：python practice/practice.py show {} --hint）".format(ex["id"]))
    if answers and ex.get("answers"):
        print("\n  參考答案：")
        for line in ex["answers"].split("\n"):
            print("    " + line)
    elif ex.get("answers"):
        print("\n  （自己答完再對：python practice/practice.py show {} --answers）".format(ex["id"]))
    manual = any(c["type"] == "manual" for c in ex["checks"])
    print("\n  做完後：python practice/practice.py {} {}".format("done" if manual else "check", ex["id"]))


def progress_line(bank, st):
    done = sum(1 for v in st.values() if v == "done")
    by = collections.OrderedDict((k, [0, 0]) for k in CRITERIA)
    for ex in bank["exercises"]:
        by[ex["criterion"]][1] += 1
        by[ex["criterion"]][0] += st[ex["id"]] == "done"
    print("完成 {} / {} 題　".format(done, len(st)) + "　".join("{} {}/{}".format(k, a, b) for k, (a, b) in by.items() if b))


# ---------------------------------------------------------------------------------------------- commands
def cmd_status(bank, pr, args):
    st = status_of(bank, pr)
    progress_line(bank, st)
    nxt = next_exercise(bank, st)
    if nxt is None:
        print("這一批題目都做完了。")
        return
    print("\n下一題：")
    print_exercise(nxt, pr)


def cmd_list(bank, pr, args):
    st = status_of(bank, pr)
    mark = {"done": "✓", "open": " ", "later": "·"}
    rows = [ex for ex in bank["exercises"]
            if (not args.criterion or ex["criterion"] == args.criterion.upper())
            and (not args.skill or args.skill in ex["skill"])
            and (not args.level or ex["level"] == args.level)
            and (not args.file or args.file.lower() in ex["file"].lower())
            and (not args.todo or st[ex["id"]] != "done")
            and (not getattr(args, "word", None) or args.word.lower() in json.dumps(ex, ensure_ascii=False).lower())]
    for ex in sorted(rows, key=lambda e: (e["level"], e["order"])):
        print("{} {}".format(mark[st[ex["id"]]], tag(ex)))
        print("      " + ex["title"])
    print("\n✓ 做完　（空白）現在可以做　· 要先做完別題　　共 {} 題".format(len(rows)))
    progress_line(bank, st)


def find(bank, ident):
    for ex in bank["exercises"]:
        if ex["id"].lower() == ident.lower():
            return ex
    sys.exit("沒有這一題：{}（用 list 看全部題號）".format(ident))


def cmd_show(bank, pr, args):
    print_exercise(find(bank, args.id), pr, hint2=args.hint, answers=args.answers)


def cmd_check(bank, pr, args):
    st0 = status_of(bank, pr)
    ex = find(bank, args.id) if args.id else next_exercise(bank, st0)
    if ex is None:
        print("沒有可以檢查的題目了。")
        return
    name = ex["file"]
    code = Code(copy_of(name))
    g = guards(name, code, pr)
    print(tag(ex))
    print("  " + ex["title"])
    pr["attempts"][ex["id"]] = pr["attempts"].get(ex["id"], 0) + 1
    hard = [x for x in g if not x.startswith("注意")]
    for x in g:
        print("\n  ✗ " + x if not x.startswith("注意") else "\n  " + x)
    if hard:
        save_progress(pr)
        print("\n先把上面的修好，再檢查這一題。看你改了什麼：python practice/practice.py diff")
        return 1
    print("\n  ✓ 程式讀得進去；設定的值、畫面上的字、別的程式要讀的名字都沒有變")
    results = run_checks(ex, code)
    for ok, msg in results:
        if not ok:
            print("  ✗ " + msg)
    if any(c["type"] == "manual" for c in ex["checks"]):
        save_progress(pr)
        return 1
    if all(ok for ok, _ in results):
        first = ex["id"] not in pr["done"]
        pr["done"].setdefault(ex["id"], datetime.date.today().isoformat())
        save_progress(pr)
        print("  ✓ 這一題通過了" + ("（第 {} 次檢查）".format(pr["attempts"][ex["id"]]) if first else ""))
        st = status_of(bank, pr)
        broken = [i for i, v in st0.items() if v == "done" and st[i] != "done"]
        if broken:
            print("\n  注意：之前通過的 {} 現在不通過了，可能是這次改動碰到了它。".format("、".join(broken)))
        print()
        progress_line(bank, st)
        nxt = next_exercise(bank, st)
        if nxt:
            print("下一題：{}　{}".format(nxt["id"], nxt["title"]))
        return 0
    save_progress(pr)
    print("\n還差一點。提示：python practice/practice.py show {} --hint".format(ex["id"]))
    return 1


def cmd_done(bank, pr, args):
    ex = find(bank, args.id)
    if not any(c["type"] == "manual" for c in ex["checks"]):
        sys.exit("這一題有自動檢查，請用 check {}。".format(ex["id"]))
    pr["done"].setdefault(ex["id"], datetime.date.today().isoformat())
    save_progress(pr)
    print("記上了：{}".format(ex["id"]))


def cmd_score(bank, pr, args):
    st = status_of(bank, pr)
    for name in bank["files"]:
        a, b = Code(original(name)), Code(copy_of(name))
        print("\n{}".format(name))
        if b.error is not None:
            print("  你的版本現在有語法錯誤（第 {} 行），先修好才量得出來。".format(b.error.lineno))
            continue
        ma, mb = metrics(a), metrics(b)
        print("  {:<34}{:>8}{:>8}".format("", "原本", "現在"))
        for k in ma:
            print("  {}{:>8}{:>8}{}".format(k + "　" * max(0, 24 - len(k)), ma[k], mb[k], "" if ma[k] == mb[k] else "   ←"))
    print()
    progress_line(bank, st)
    print("這些是數得出來的部分。100 分的評分表另外要人讀過才給得出分數，做完一批之後可以再請人評一次。")


def cmd_diff(bank, pr, args):
    any_change = False
    for name in bank["files"]:
        a, b = read(original(name)).split("\n"), read(copy_of(name)).split("\n")
        d = list(difflib.unified_diff(a, b, "原本/" + name, "你的/" + name, lineterm="", n=2))
        if d:
            any_change = True
            print("\n".join(d))
    if not any_change:
        print("你的版本和原本完全一樣，還沒有改動。")


def cmd_run(bank, pr, args):
    name = "SFT_WM_nochange_EN.py"
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print("用機器人跑你的版本（不開視窗、不放聲音；縮短的擬合與一個區塊，要幾分鐘）…")
    print("  資料寫在 practice/work/data/，不會碰到真的 data/。\n")
    r = subprocess.run([sys.executable, copy_of(name), "--robot", "--quick"], env=env)
    print("\n" + ("跑完了，沒有出錯。" if r.returncode == 0 else "中途出錯了（結束碼 {}）。往上看最後幾行的錯誤訊息。".format(r.returncode)))
    return r.returncode


def cmd_reset(bank, pr, args):
    if args.file not in bank["files"]:
        sys.exit("可以重設的檔案：{}".format("、".join(bank["files"])))
    if not args.yes:
        sys.exit("這會丟掉你在 practice/work/{} 的所有改動。確定的話加上 --yes。".format(args.file))
    shutil.copyfile(original(args.file), copy_of(args.file))
    pr["copied_from"][args.file] = sha(read(original(args.file)))
    for ex in bank["exercises"]:
        if ex["file"] == args.file:
            pr["done"].pop(ex["id"], None)
    save_progress(pr)
    print("已經從原始檔重新複製：practice/work/{}".format(args.file))


def page_data(bank, pr):
    st = status_of(bank, pr)
    items = []
    for ex in bank["exercises"]:
        code = Code(copy_of(ex["file"]))
        loc = locate(ex, code)
        items.append(dict(id=ex["id"], file=ex["file"], criterion=ex["criterion"], skill=ex["skill"], level=ex["level"],
                          minutes=ex["minutes"], title=ex["title"], why=ex.get("why", ""), task=ex.get("task", ""),
                          learn=ex.get("learn", ""), hint=ex.get("hint", ""), hint2=ex.get("hint2", ""), needs=ex["needs"],
                          line=loc[0] if loc else None, status=st[ex["id"]], done_on=pr["done"].get(ex["id"]),
                          attempts=pr["attempts"].get(ex["id"], 0),
                          manual=any(c["type"] == "manual" for c in ex["checks"])))
    nxt = next_exercise(bank, st)
    return dict(built=datetime.date.today().isoformat(), criteria=CRITERIA, levels=LEVELS, items=items, next=nxt["id"] if nxt else None)


def cmd_page(bank, pr, args):
    """practice/index.html is a whole document (opens from the disk by double-click). --fragment PATH also writes the
    same page without the document wrapper, which is the form a hosted page wants."""
    body = read(TEMPLATE).replace("/*DATA*/null", json.dumps(page_data(bank, pr), ensure_ascii=False).replace("</", "<\\/"))
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write('<!doctype html>\n<html lang="zh-Hant">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n</head>\n<body>\n' + body + "</body>\n</html>\n")
    if getattr(args, "fragment", None):
        with open(args.fragment, "w", encoding="utf-8") as f:
            f.write(body)
    print("寫好了：practice/index.html（用瀏覽器打開）")


def main(argv=None):
    p = argparse.ArgumentParser(description="小步練習：在實驗程式的複本上一次改一點。", formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("status")
    for name in ("list", "search"):
        s = sub.add_parser(name)
        if name == "search":
            s.add_argument("word")
        s.add_argument("--criterion", "-c")
        s.add_argument("--skill", "-s")
        s.add_argument("--level", "-l", type=int)
        s.add_argument("--file", "-f")
        s.add_argument("--todo", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("id")
    s.add_argument("--hint", action="store_true")
    s.add_argument("--answers", action="store_true")
    s = sub.add_parser("next")
    s = sub.add_parser("check")
    s.add_argument("id", nargs="?")
    s = sub.add_parser("done")
    s.add_argument("id")
    sub.add_parser("score")
    sub.add_parser("diff")
    sub.add_parser("run")
    s = sub.add_parser("page")
    s.add_argument("--fragment")
    s = sub.add_parser("reset")
    s.add_argument("file")
    s.add_argument("--yes", action="store_true")
    args = p.parse_args(argv)
    bank, pr = load_bank(), load_progress()
    made = ensure_copies(bank, pr)
    for name in made:
        print("做了一份練習用的複本：practice/work/{}（之後都改這一份）".format(name))
    cmd = {"status": cmd_status, "next": cmd_status, "list": cmd_list, "search": cmd_list, "show": cmd_show, "check": cmd_check,
           "done": cmd_done, "score": cmd_score, "diff": cmd_diff, "run": cmd_run, "page": cmd_page, "reset": cmd_reset,
           None: cmd_status}[args.cmd]
    return cmd(bank, pr, args) or 0


if __name__ == "__main__":
    sys.exit(main())
