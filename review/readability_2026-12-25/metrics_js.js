/* Objective size numbers for a JavaScript file (no judgement). Usage: node metrics_js.js file... */
const acorn = require("./jsdeps/node_modules/acorn"), walk = require("./jsdeps/node_modules/acorn-walk"), fs = require("fs");
const CTRL = new Set(["IfStatement", "ForStatement", "ForOfStatement", "ForInStatement", "WhileStatement", "DoWhileStatement", "SwitchStatement", "TryStatement"]);
const FN = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
function one(path) {
  let src = fs.readFileSync(path, "utf8");
  src = src.replace(/(["'`])[A-Za-z0-9+/=]{2000,}\1/g, '"<embedded binary removed>"');      // a compiled module embedded as base64 is not code to read
  const lines = src.split("\n"), comments = [];
  const ast = acorn.parse(src, { ecmaVersion: "latest", sourceType: "script", allowAwaitOutsideFunction: true, allowReturnOutsideFunction: true, locations: true, onComment: comments });
  const commentLines = new Set(); comments.forEach(c => { for (let l = c.loc.start.line; l <= c.loc.end.line; l++) commentLines.add(l); });
  const onlyComment = [...commentLines].filter(l => /^\s*(\/\/|\/\*|\*)/.test(lines[l - 1])).length;
  const blank = lines.filter(l => !l.trim()).length;
  const fns = [];
  (function visit(node, fnDepth, ctrlDepth, cur) {
    if (!node || typeof node.type !== "string") return;
    let f = cur, fd = fnDepth, cd = ctrlDepth;
    if (FN.has(node.type)) {
      f = { name: (node.id && node.id.name) || "(anonymous)", at: node.loc.start.line, lines: node.loc.end.line - node.loc.start.line + 1, fn_depth: fnDepth + 1, max_nesting: 0, inner_functions: 0 };
      if (cur) cur.inner_functions++;
      fns.push(f); fd = fnDepth + 1; cd = 0;
    } else if (CTRL.has(node.type)) { cd = ctrlDepth + 1; if (cur) cur.max_nesting = Math.max(cur.max_nesting, cd); }
    for (const k of Object.keys(node)) {
      const v = node[k];
      if (Array.isArray(v)) v.forEach(x => x && typeof x.type === "string" && visit(x, fd, cd, f));
      else if (v && typeof v.type === "string") visit(v, fd, cd, f);
    }
  })(ast, 0, 0, null);
  // name anonymous functions from "const x = (...) =>" / "x: function" where possible
  walk.simple(ast, {
    VariableDeclarator(n) { if (n.init && FN.has(n.init.type) && n.id.name) { const f = fns.find(g => g.at === n.init.loc.start.line && g.name === "(anonymous)"); if (f) f.name = n.id.name; } },
    Property(n) { if (n.value && FN.has(n.value.type) && n.key.name) { const f = fns.find(g => g.at === n.value.loc.start.line && g.name === "(anonymous)"); if (f) f.name = n.key.name; } },
    AssignmentExpression(n) { if (n.right && FN.has(n.right.type)) { const f = fns.find(g => g.at === n.right.loc.start.line && g.name === "(anonymous)"); if (f) f.name = src.slice(n.left.start, n.left.end); } },
  });
  const capsSpans = [];
  walk.simple(ast, { VariableDeclaration(n) { if (n.declarations.every(d => d.id.name && d.id.name.toUpperCase() === d.id.name)) capsSpans.push([n.loc.start.line, n.loc.end.line]); } });
  let nums = 0, magic = 0;
  walk.simple(ast, { Literal(n) { if (typeof n.value === "number") { nums++; if (![0, 1, 2].includes(n.value) && !capsSpans.some(([a, b]) => a <= n.loc.start.line && n.loc.start.line <= b)) magic++; } } });
  const names = new Set(); walk.simple(ast, { Identifier(n) { names.add(n.name); } });
  const big = fns.slice().sort((a, b) => b.lines - a.lines);
  return { file: path, lines: lines.length, blank, comment_only_lines: onlyComment, lines_with_a_comment: commentLines.size,
    code_lines: lines.length - blank - onlyComment, functions: fns.length, named_functions: fns.filter(f => f.name !== "(anonymous)").length,
    longest_functions: big.slice(0, 6), functions_over_60_lines: fns.filter(f => f.lines > 60).length,
    deepest_function_inside_function: Math.max(...fns.map(f => f.fn_depth)),
    max_nesting_in_one_function: Math.max(...fns.map(f => f.max_nesting)),
    numeric_literals: nums, numeric_literals_not_0_1_2_outside_ALLCAPS_declarations: magic,
    lines_over_120_chars: lines.filter(l => l.length > 120).length, lines_over_160_chars: lines.filter(l => l.length > 160).length,
    distinct_names_of_1_or_2_chars: [...names].filter(n => n.length <= 2).sort() };
}
console.log(JSON.stringify(process.argv.slice(2).map(one), null, 1));
