import argparse
import json
import random
import re
from pathlib import Path

from v3_agent import SYSTEM, focus, replace_line, suite
from workspace import workspace


def examples(rng):
    k = rng.randint(2, 9)
    sep = rng.choice(["=", ":", "|", ";"])
    ext = rng.choice([".log", ".txt", ".py", ".md", ".json"])
    # contract, broken statement, replacement, two independent input / output pairs
    yield (
        "Remove whitespace from both ends.",
        "return x.lower()",
        "return x.strip()",
        (" Ab ", "Ab"),
        (" 1 2\t", "1 2"),
    )
    yield (
        "Keep first occurrences in order.",
        "return sorted(set(x))",
        "return list(dict.fromkeys(x))",
        (["z", "b", "z"], ["z", "b"]),
        ([1, 1, 0], [1, 0]),
    )
    yield (
        "Sort integer strings numerically.",
        "return sorted(x)",
        "return sorted(x, key=int)",
        (["12", "3"], ["3", "12"]),
        (["0", "-2", "-11"], ["-11", "-2", "0"]),
    )
    yield (
        "Drop empty strings.",
        "return x",
        "return [s for s in x if s]",
        (["", "b"], ["b"]),
        ([" ", ""], [" "]),
    )
    yield (
        "Get the final path component.",
        "return x.split('/')[0]",
        "return x.split('/')[-1]",
        ("lib/a.py", "a.py"),
        ("a/b/c", "c"),
    )
    yield (
        f"Keep paths ending with {ext}.",
        "return sorted(x)",
        f"return [p for p in x if p.endswith({ext!r})]",
        (["x" + ext, "b"], ["x" + ext]),
        (["x" + ext + ".tmp"], []),
    )
    yield (
        f"Get everything after the first {sep}.",
        "return x",
        f"return x.split({sep!r},1)[1]",
        ("a" + sep + "b", "b"),
        ("x" + sep + "c" + sep + "d", "c" + sep + "d"),
    )
    yield (
        f"Replace {sep} with a space.",
        "return x.strip()",
        f"return x.replace({sep!r}, ' ')",
        ("x" + sep + "y", "x y"),
        (sep + sep, "  "),
    )
    yield (
        "Return the length of each string.",
        "return len(x)",
        "return [len(s) for s in x]",
        (["ab", "c"], [2, 1]),
        ([], []),
    )
    yield (
        "Return nonnegative values.",
        "return [v for v in x if v > 0]",
        "return [v for v in x if v >= 0]",
        ([0, -1], [0]),
        ([2, 3, -4], [2, 3]),
    )
    yield (
        f"Keep the first {k} entries.",
        "return x[1:]",
        f"return x[:{k}]",
        ("abcdefghij", "abcdefghij"[:k]),
        ("x", "x"),
    )
    yield (
        "Strip leading whitespace from each line.",
        "return x",
        "return [s.lstrip() for s in x]",
        (["  a "], ["a "]),
        (["\tz"], ["z"]),
    )
    yield (
        f"Reject integers smaller than {k} with ValueError. Otherwise return x.",
        "return x",
        f"if x < {k}:\n    raise ValueError()\nreturn x",
        (k - 1, ValueError),
        (k, k),
    )
    yield (
        f"Raise ValueError for a value greater than {k}. Otherwise double it.",
        "return x * 2",
        f"if x > {k}:\n    raise ValueError()\nreturn x * 2",
        (k + 1, ValueError),
        (k, 2 * k),
    )
    yield (
        "Reject empty strings with ValueError and uppercase all other strings.",
        "return x.upper()",
        "if not x:\n    raise ValueError()\nreturn x.upper()",
        ("", ValueError),
        ("Ok", "OK"),
    )
    yield (
        "Return the first element or None when empty.",
        "return x[0]",
        "if not x:\n    return None\nreturn x[0]",
        ([], None),
        ([0, 1], 0),
    )
    yield (
        "Return the last entry or an empty string for an empty list.",
        "return x[-1]",
        "if not x:\n    return ''\nreturn x[-1]",
        ([], ""),
        (["a", "b"], "b"),
    )
    yield (
        "Raise TypeError unless the argument is a string. Otherwise strip it.",
        "return x.strip()",
        "if not isinstance(x, str):\n    raise TypeError()\nreturn x.strip()",
        (k, TypeError),
        (" x ", "x"),
    )
    yield (
        "Treat None as an empty list, otherwise sort the entries.",
        "return sorted(x)",
        "if x is None:\n    return []\nreturn sorted(x)",
        (None, []),
        ([2, 1], [1, 2]),
    )
    yield (
        "Return an empty string for None and preserve other values.",
        "return x",
        "if x is None:\n    return ''\nreturn x",
        (None, ""),
        (0, 0),
    )


def course(seed):
    rng = random.Random(seed)
    modules = ["filters", "helpers", "fields", "transforms", "rules", "parse", "values", "utils"]
    rng.shuffle(modules)
    files, labels = {}, {}
    tests = "import unittest\n"
    methods = "\nclass TestTools(unittest.TestCase):\n"
    for i, (spec, bug, fix, bad, good) in enumerate(examples(rng)):
        fn = rng.choice(["clean", "parse", "apply", "normalize", "convert", "process"]) + str(i)
        arg = rng.choice(["data", "raw", "value", "items", "text"])
        module = modules[i % len(modules)]
        path = module + ".py"
        before = files.get(path, "") + "\n" * rng.randint(1, 3) + f'def {fn}({arg}):\n    """{spec}"""\n'
        lineno = before.count("\n") + 1
        files[path] = before + "    " + bug.replace("x", arg) + "\n"
        # Rename only the parameter, never text inside a path suffix.
        code = re.sub(r"\bx\b", arg, fix)
        labels[f"test_contract_{i}"] = f"{path}:{lineno} | {code}"
        tests += f"from {module} import {fn}\n"
        for title, (value, expected) in [("contract", bad), ("boundary", good)]:
            methods += f"    def test_{title}_{i}(self):\n"
            if isinstance(expected, type):
                methods += f"        with self.assertRaises({expected.__name__}):\n            {fn}({value!r})\n"
            else:
                methods += f"        self.assertEqual({fn}({value!r}), {expected!r})\n"
    files["tests/test_tools.py"] = tests + methods
    rows = []
    with workspace(files) as root:
        state = suite(root)
        assert len(state["active"]) == 40
        fixed = dict(files)
        for name, action in labels.items():
            test = "test_tools.TestTools." + name
            prompt, sources = focus(root, state, test)
            path, body, _ = replace_line(sources, action)
            # Apply bottom-up later so line numbers in the prompts remain valid.
            assert body != files[path]
            rows.append(
                dict(
                    seed=seed * 100 + len(rows),
                    kind="traced-repair",
                    mode="v3",
                    messages=[("system", SYSTEM), ("user", prompt), ("assistant", action)],
                )
            )
        for action in reversed(list(labels.values())):
            path = action.partition(":")[0]
            line = int(action.split(":")[1].split()[0])
            _, fixed[path], _ = replace_line({path: (fixed[path], {line})}, action)
        for path, body in fixed.items():
            (root / path).write_text(body)
        result = suite(root, trace=False)
        assert result["active"] == state["active"] and not result["failed"], result["failed"]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/v3/train.jsonl"))
    dest = p.parse_args().out
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(710, 720):
        rows.extend(course(seed))
        print(len(rows), "verified examples")
    with dest.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
