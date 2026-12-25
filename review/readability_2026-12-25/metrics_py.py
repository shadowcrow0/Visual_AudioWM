"""Objective size numbers for a Python file (no judgement). Usage: metrics_py.py file..."""
import ast, io, json, sys, tokenize
CTRL = (ast.If, ast.For, ast.While, ast.Try, ast.With)
def depth(node, d=0):
    best = d
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and d > 0:
            continue
        best = max(best, depth(ch, d + 1 if isinstance(ch, CTRL) else d))
    return best
def one(path):
    src = open(path, encoding="utf-8").read(); lines = src.split("\n"); tree = ast.parse(src)
    com = set(); 
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT: com.add(tok.start[0])
    only_comment = sum(1 for i in com if lines[i-1].lstrip().startswith("#"))
    blank = sum(1 for l in lines if not l.strip())
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    fl = sorted(((n.end_lineno - n.lineno + 1, n.name, n.lineno, depth(n)) for n in funcs), reverse=True)
    top_stmt_lines = sum((n.end_lineno - n.lineno + 1) for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)))
    # numeric literals that are not in an assignment to an ALL_CAPS name
    caps_spans = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.upper() == t.id for t in n.targets):
            caps_spans.append((n.lineno, n.end_lineno))
    def in_caps(ln): return any(a <= ln <= b for a, b in caps_spans)
    nums = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
    magic = [n for n in nums if n.value not in (0, 1, 2, -1) and not in_caps(n.lineno)]
    caps = sorted({t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id.upper() == t.id and len(t.id) > 2})
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return dict(file=path, lines=len(lines), blank=blank, comment_only_lines=only_comment, lines_with_a_comment=len(com),
                code_lines=len(lines) - blank - only_comment, functions=len(funcs), classes=sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
                longest_functions=[dict(lines=a, name=b, at=c, max_nesting=d) for a, b, c, d in fl[:5]],
                functions_over_60_lines=sum(1 for f in fl if f[0] > 60),
                module_level_statement_lines=top_stmt_lines,
                max_nesting_anywhere=max([depth(tree)] + [f[3] for f in fl]),
                numeric_literals=len(nums), numeric_literals_not_0_1_2_outside_ALLCAPS_assignments=len(magic),
                ALLCAPS_names_defined=len(caps), lines_over_120_chars=sum(1 for l in lines if len(l) > 120),
                lines_over_160_chars=sum(1 for l in lines if len(l) > 160),
                distinct_names_of_1_or_2_chars=sorted(n for n in names if len(n) <= 2),
                names_starting_with_underscore=len({n for n in names if n.startswith("_")}))
print(json.dumps([one(p) for p in sys.argv[1:]], ensure_ascii=False, indent=1))
