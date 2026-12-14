"""Extra checks and local edits inferred from the failing public unittest."""

import ast
import re
import shlex

from env import read_file, run
from workspace import require


def method(root, failure):
    source, _ = read_file(root, failure["file"], 128000)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.lineno == failure["line"]:
            return node


def strings(node):
    if isinstance(node, ast.List) and all(
        isinstance(v, ast.Constant) and isinstance(v.value, str) for v in node.elts
    ):
        return [v.value for v in node.elts]


def filter_examples(test, fn):
    # Pointwise filters should commute with permutations and preserve repeated inputs.
    doc = (ast.get_docstring(fn) or "").lower()
    if not doc.startswith(("keep ", "exclude ", "discard ", "filter ", "drop ")):
        return
    if re.search(
        r"\b(first|last|unique|duplicates?|distinct|sort\w*|alternate|every|index|limit)\b", doc
    ):
        return
    for node in ast.walk(test):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "assertEqual"
            and len(node.args) == 2
        ):
            continue
        call, target = node.args
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == fn.name
            and len(call.args) == 1
        ):
            continue
        rows, want = strings(call.args[0]), strings(target)
        if not rows or not want or len(rows) > 32 or len(rows) <= len(want):
            continue
        if [v for v in rows if v in want] != want:
            continue
        yield rows[::-1], want[::-1]
        yield rows + rows, want + want


def checks_and_edits(root, failure, sources):
    test = method(root, failure)
    checks, edits = [], []
    if not test:
        return checks, edits
    calls = [n for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    raises = [
        n.args[0].id
        for n in ast.walk(test)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "assertRaises"
        and n.args
        and isinstance(n.args[0], ast.Name)
        and n.args[0].id in ("ValueError", "TypeError")
    ]
    for path, (body, hits) in sources.items():
        mod = path[:-3].replace("/", ".")
        if not all(part.isidentifier() for part in mod.split(".")):
            continue
        for fn in ast.parse(body).body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            call = next((n for n in calls if n.func.id == fn.name), None)
            if not call:
                continue
            for rows, want in filter_examples(test, fn):
                code = f"from {mod} import {fn.name}\nassert {fn.name}({rows!r}) == {want!r}"
                if len(code) < 4096:
                    checks.append(code)
            lines = body.splitlines()
            # Try adding a boundary check ahead of the first executable statement.
            first = next((n for n in fn.body if not isinstance(n, ast.Expr)), None)
            if first and first.lineno in hits and raises:
                n = first.lineno
                params = fn.args.posonlyargs + fn.args.args
                for arg, value in zip(params, call.args):
                    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
                        condition = f"{arg.arg} < 0"
                    elif isinstance(value, ast.Constant) and value.value == 0:
                        condition = f"{arg.arg} <= 0"
                    elif isinstance(value, (ast.List, ast.Tuple)) and not value.elts:
                        condition = f"not {arg.arg}"
                    else:
                        continue
                    edits.append(
                        f"{path}:{n} | if {condition}:\n    raise {raises[0]}()\n{lines[n - 1].strip()}"
                    )
            # Suppress an unwanted empty group without consuming the iterator twice.
            empty_result = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "assertEqual"
                and len(n.args) == 2
                and isinstance(n.args[1], ast.List)
                and not n.args[1].elts
                and call in ast.walk(n.args[0])
                for n in ast.walk(test)
            )
            if empty_result and "_group" not in body:
                for node in ast.walk(fn):
                    if isinstance(node, ast.Yield) and node.value and node.lineno in hits:
                        if (
                            lines[node.lineno - 1].strip().startswith("yield ")
                            and node.end_lineno == node.lineno
                        ):
                            edits.append(
                                f"{path}:{node.lineno} | _group = {ast.unparse(node.value)}\n"
                                "if _group:\n    yield _group"
                            )
    return checks, edits


def verify_filters(root, checks):
    for code in checks:
        status, out, err = run(root, shlex.join(["python3", "-B", "-c", code]), report=True)
        require(
            status == "0",
            "Inferred pointwise filter check failed: " + code[-280:] + "\n" + (err or out)[-80:],
        )
