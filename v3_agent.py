import ast
import json
import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from env import read_file, run
from rollout import batch_reply
from v3_rules import checks_and_edits, verify_filters
from workspace import preview, publish_all, require, snapshot, validate_path

TRACE = Path(__file__).with_name("v3_trace.py").read_text()
SYSTEM = (
    "Repair the Python function that failed. Return path:line | replacement code. "
    "Replace one executed line. For a block, add up to seven more lines with relative indentation. "
    "Keep other behavior intact. No markdown or explanations."
)


def suite(root, seed=1, trace=True):
    env = "TRACE_LINES=1 " if trace else ""
    command = f"{env}PYTHONHASHSEED={seed} python3 -B -c " + shlex.quote(TRACE)
    status, out, err = run(root, command, report=True)
    require(status == "0", f"Cannot run the unittest suite ({status}). {err[-400:]}")
    state = json.loads(out)
    require(
        isinstance(state, dict) and isinstance(state.get("active"), list) and len(state["active"]) >= 2,
        "Need at least two active Python unittests.",
    )
    require(
        isinstance(state.get("failed"), dict) and set(state["failed"]) <= set(state["active"]),
        "Invalid test result.",
    )
    return state


def focus(root, state, failure):
    info = state["failed"][failure]
    test, _ = read_file(root, info["file"], 128000)
    require(test and isinstance(info["line"], int), "Could not read the failing test.")
    lines = test.splitlines()
    start = info["line"] - 1
    excerpt = []
    for row in lines[start : start + 16]:
        if excerpt and row.lstrip().startswith(("def ", "class ", "@")):
            break
        excerpt.append(row)
    hits = {}
    for location in reversed(info["hits"]):
        path, _, number = location.rpartition(":")
        p = Path(path)
        if (
            not number.isdecimal()
            or path in state["tests"]
            or p.name.startswith(("test", "conftest"))
            or p.name.endswith("_test.py")
            or any(x in ("test", "tests") for x in p.parts)
        ):
            continue
        validate_path(path)
        hits.setdefault(path, set()).add(int(number))
    files, excerpts = {}, []
    for path, executed in hits.items():
        body, _ = read_file(root, path, 32768)
        if not body:
            continue
        functions = [
            n
            for n in ast.walk(ast.parse(body))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        options = [n for n in functions if any(n.lineno < i <= n.end_lineno for i in executed)]
        if not options:
            continue
        fn = min(options, key=lambda n: (n.name not in "\n".join(excerpt), n.end_lineno - n.lineno))
        active = {i for i in executed if fn.lineno < i <= fn.end_lineno}
        lines = body.splitlines()
        lo = max(fn.lineno, max(active) - 24)
        hi = min(fn.end_lineno, lo + 39)
        shown = [f"{n}: {lines[n - 1][:180]}" for n in range(lo, hi + 1)]
        files[path] = (body, {n for n in active if lo <= n <= hi})
        excerpts.append(path + "\n" + "\n".join(shown))
        if len(files) == 3:
            break
    require(files, "No editable Python function was traced for " + failure)
    prompt = (
        f"Failing test: {failure}\n"
        + "\n".join(excerpt)[:900]
        + "\nFailure:\n"
        + info["error"][-650:]
        + "\nImplementation:\n"
        + "\n".join(excerpts)
    )
    return prompt, files


def replace_line(files, action):
    match = re.fullmatch(r"([^:\n|]+):([0-9]{1,6})[ \t]*\|[ \t]*(.+)", action.strip(), re.S)
    require(match and match[1] in files, "Use a displayed path and line.")
    path, n = match[1], int(match[2])
    original, allowed = files[path]
    require(n in allowed, "Choose a line executed by this test.")
    block = match[3].splitlines()
    require(1 <= len(block) <= 8 and len(match[3]) <= 1200, "Use a small block of at most eight lines.")
    lines = original.splitlines(keepends=True)
    old = lines[n - 1]
    indent = re.match(r"[ \t]*", old)[0]
    ending = old[len(old.rstrip("\r\n")) :]
    lines[n - 1] = (ending or "\n").join(indent + line.rstrip() for line in block) + ending
    body = "".join(lines)
    require(len(body.encode()) <= 32768, "Edited file exceeds 32 KiB.")
    try:
        key = ast.dump(ast.parse(body))
    except SyntaxError as e:
        raise ValueError(str(e)) from e
    require(key != ast.dump(ast.parse(original)), "This does not change the code.")
    return path, body, key


def validate(root, state, guard):
    final = suite(root, seed=19, trace=False)
    require(final["active"] == state["active"] and not final["failed"], "Fresh-process recheck failed.")
    folder = "tests" if (root / "tests").is_dir() else "."
    code, text, err = run(root, f"python3 -B -m unittest discover -s {folder} 2>&1", report=True)
    require(
        code == "0"
        and re.search(r"^Ran [1-9]\d* tests? in ", text, re.M)
        and re.search(r"^OK(?:\s|$)", text, re.M),
        "Full suite failed. " + (text or err)[-320:],
    )
    if guard:
        code, text, err = run(root, "set -o pipefail\n" + guard, report=True)
        require(code == "0", "Extra check failed. " + (err or text)[-320:])


def search(stage, files, turns, guard="", log=None, *, rules=True):
    log = [] if log is None else log
    state = suite(stage)
    require(state["failed"], "The suite already passes.")
    seen, edits, tried = set(), {}, {}
    retained = []
    for turn in range(turns):
        failing = set(state["failed"])
        name = min(sorted(failing), key=lambda k: tried.get(k, 0))
        prompt, sources = focus(stage, state, name)
        checks, templates = [], []
        if rules:
            checks, templates = checks_and_edits(stage, state["failed"][name], sources)
        history = [("system", SYSTEM), ("user", prompt)]
        if name in tried:
            prior = next(row for row in reversed(log) if row["test"] == name)
            history += [
                ("assistant", prior["action"]),
                ("user", "Rejected. " + prior["reason"] + "\nTry a different fix."),
            ]
        proposals = yield history
        tried[name] = tried.get(name, 0) + 1
        for i, action in enumerate([*proposals, *templates]):
            origin = "model" if i < len(proposals) else "template"
            entry = dict(
                turn=turn + 1,
                test=name,
                action=action,
                before=len(failing),
                accepted=False,
                origin=origin,
                checks=checks,
                reason="",
            )
            log.append(entry)
            try:
                path, body, key = replace_line(sources, action)
                require(path in files and path not in state["tests"], "Not a tracked implementation.")
                signature = (tuple(sorted(edits.items())), path, key)
                require(signature not in seen, "Repeated proposal.")
                seen.add(signature)
                previous = sources[path][0]
                (stage / path).write_bytes(body.encode())
                try:
                    new = suite(stage)
                    remain = set(new["failed"])
                    require(state["active"] == new["active"], "Test membership changed.")
                    require(
                        remain < failing and name not in remain,
                        "Introduced a regression."
                        if remain - failing
                        else new["failed"].get(name, {}).get("error", "No improvement.")[-360:],
                    )
                    verify_filters(stage, checks)
                    if not remain:
                        verify_filters(stage, retained)
                        validate(stage, new, guard)
                    retained.extend(checks)
                    entry.update(accepted=True, after=len(remain))
                    state = new
                    edits[path] = body
                finally:
                    if not entry["accepted"]:
                        (stage / path).write_bytes(previous.encode())
            except (ValueError, RecursionError) as err:
                entry["reason"] = str(err)[:420]
                continue
            if not remain:
                return edits
            tried.clear()
            break
    return {}


def stage_copy(stage, files):
    for name, (data, mode) in files.items():
        dst = stage / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        dst.chmod(mode & 0o777)


def mend(model, tok, root, turns, count, guard=""):
    from workspace import clean

    files = snapshot(root)
    log = []
    with TemporaryDirectory(dir="/tmp") as directory:
        stage = Path(directory)
        stage_copy(stage, files)
        session = search(stage, files, turns, guard, log)
        batch, index = None, 0
        while True:
            try:
                history = session.send(batch)
            except StopIteration as done:
                edits = done.value
                break
            finally:
                for row in log[index:]:
                    result = (
                        f"{row['before']} -> {row['after']} failures"
                        if row["accepted"]
                        else row["reason"][-200:]
                    )
                    print(row["origin"], clean(row["action"]), clean(result))
                    if row["accepted"] and row["checks"]:
                        print("Passed inferred filter checks", clean("\n".join(row["checks"])))
                index = len(log)
            print(clean(history[1][1].splitlines()[0]), flush=True)
            batch = batch_reply(model, tok, [history] * count, 128, 0.6, greedy_rows=1)
    if not edits:
        print("No complete repair. All staged changes discarded.")
        return
    print("Full suite and fresh-process checks passed.")
    print(clean("".join(preview(files, p, body) for p, body in edits.items())))
    if input("Save the entire repair in the workspace? [y/N] ").strip().lower() in ("y", "yes"):
        publish_all(root, files, edits)
        print("Saved", clean(", ".join(edits)))
    else:
        print("Discarded all drafts.")
