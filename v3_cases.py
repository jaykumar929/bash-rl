import shlex

from env import run
from v3_agent import suite
from workspace import workspace

# Two separate defects per project. Each function has two visible cases and two private inputs.
DEV = {
    "labels": (
        (
            "clean_label",
            "Strip surrounding spaces.",
            "s.lower()",
            "s.strip()",
            [(" A ", "A"), ("b", "b"), (" x  y ", "x  y"), ("", "")],
        ),
        (
            "distinct",
            "Drop duplicate labels in encounter order.",
            "sorted(set(s))",
            "list(dict.fromkeys(s))",
            [
                (["z", "a", "z"], ["z", "a"]),
                ([], []),
                (["c", "c", "a", "b"], ["c", "a", "b"]),
                (["a"], ["a"]),
            ],
        ),
    ),
    "logfiles": (
        (
            "keep_logs",
            "Keep names ending with .log.",
            "s",
            "[x for x in s if x.endswith('.log')]",
            [
                (["b.csv", "a.log"], ["a.log"]),
                ([], []),
                ([".log.bak", "a.log", "a.log"], ["a.log", "a.log"]),
                (["a.LOG"], []),
            ],
        ),
        (
            "basename",
            "Get the final slash-separated component.",
            "s.split('/')[0]",
            "s.split('/')[-1]",
            [("logs/current", "current"), ("job", "job"), ("a/b/c", "c"), ("/tmp/", "")],
        ),
    ),
    "quota": (
        (
            "jobs",
            "Raise ValueError for negative job counts. Return all other values.",
            "s",
            "s",
            [(-1, ValueError), (0, 0), (-4, ValueError), (20, 20)],
            "if s < 0:\n        raise ValueError()",
        ),
        (
            "first_job",
            "Return the first job or None when empty.",
            "s[0]",
            "s[0]",
            [([], None), (["a"], "a"), ([0, 1], 0), (["", "b"], "")],
            "if not s:\n        return None",
        ),
    ),
    "order": (
        (
            "numeric",
            "Sort strings by numeric value.",
            "sorted(s)",
            "sorted(s,key=int)",
            [
                (["12", "3"], ["3", "12"]),
                ([], []),
                (["1", "-1", "0"], ["-1", "0", "1"]),
                (["7", "7"], ["7", "7"]),
            ],
        ),
        (
            "limit",
            "Select the first two entries.",
            "s[-2:]",
            "s[:2]",
            [(["a", "b", "c"], ["a", "b"]), ([], []), (["b"], ["b"]), ([1, 2, 3, 4], [1, 2])],
        ),
    ),
}

TEST = {
    "manifest": (
        (
            "visible",
            "Exclude dot-prefixed names. Keep order.",
            "sorted(s)",
            "[x for x in s if not x.startswith('.')]",
            [
                (["z", ".env", "a"], ["z", "a"]),
                (["a"], ["a"]),
                ([".git", "a.b", "c"], ["a.b", "c"]),
                (["."], []),
            ],
        ),
        (
            "without_ext",
            "Drop only the last dot extension.",
            "s.split('.')[0]",
            "s.rsplit('.',1)[0]",
            [("app.tar.gz", "app.tar"), ("README", "README"), ("a.b.c.d", "a.b.c"), ("file.", "file")],
        ),
    ),
    "options": (
        (
            "long_flags",
            "Keep options starting with -- except the bare separator --.",
            "s",
            "[x for x in s if x.startswith('--') and x!='--']",
            [(["--", "-x", "--ok"], ["--ok"]), ([], []), (["--a=b", "a--"], ["--a=b"]), (["--"], [])],
        ),
        (
            "key",
            "Return the part before the first equals sign.",
            "s.split('=')[-1]",
            "s.split('=',1)[0]",
            [("a=b=c", "a"), ("option", "option"), ("x=", "x"), ("=q", "")],
        ),
    ),
    "limits": (
        (
            "positive",
            "Raise ValueError for zero or negative sizes, otherwise return the size.",
            "s",
            "s",
            [(0, ValueError), (1, 1), (-2, ValueError), (7, 7)],
            "if s <= 0:\n        raise ValueError()",
        ),
        (
            "cap",
            "Return the smaller of the given number and 100.",
            "max(100,s)",
            "min(100,s)",
            [(21, 21), (100, 100), (230, 100), (-1, -1)],
        ),
    ),
    "histogram": (
        (
            "counts",
            "Count occurrences of each string in a dictionary.",
            "dict.fromkeys(s,1)",
            "{x:s.count(x) for x in s}",
            [
                (["a", "a", "b"], {"a": 2, "b": 1}),
                ([], {}),
                (["q", "q", "q"], {"q": 3}),
                (["x", "y", "x"], {"x": 2, "y": 1}),
            ],
        ),
        (
            "by_length",
            "Sort strings by increasing length, stable on ties.",
            "sorted(s)",
            "sorted(s,key=len)",
            [
                (["abc", "b"], ["b", "abc"]),
                ([], []),
                (["z", "a", "x"], ["z", "a", "x"]),
                (["bb", "", "a"], ["", "a", "bb"]),
            ],
        ),
    ),
    "unicode": (
        (
            "size",
            "Compute UTF-8 byte length.",
            "len(s)",
            "len(s.encode('utf-8'))",
            [("é", 2), ("ascii", 5), ("中文", 6), ("☕", 3)],
        ),
        (
            "fold",
            "Apply Unicode case folding.",
            "s.lower()",
            "s.casefold()",
            [("Straße", "strasse"), ("OK", "ok"), ("ß", "ss"), ("Σς", "σσ")],
        ),
    ),
    "cleanup": (
        (
            "discard_comments",
            "Discard lines whose first nonspace character is #.",
            "s",
            "[x for x in s if not x.lstrip().startswith('#')]",
            [([" # hi", "ok"], ["ok"]), (["ok"], ["ok"]), (["x#y", "#a"], ["x#y"]), (["", "\t#"], [""])],
        ),
        (
            "endings",
            "Remove only trailing carriage returns.",
            "s.strip()",
            "s.rstrip('\\r')",
            [(" a \r", " a "), ("abc", "abc"), ("\rb\r", "\rb"), ("x  ", "x  ")],
        ),
    ),
    "paths": (
        (
            "parts",
            "Split on colons and skip empty fields.",
            "s.split(':')",
            "[x for x in s.split(':') if x]",
            [("a::b", ["a", "b"]), ("a", ["a"]), ("::", []), (":/bin:/lib:", ["/bin", "/lib"])],
        ),
        (
            "slashes",
            "Change backslashes to forward slashes.",
            "s",
            "s.replace(chr(92),'/')",
            [("x\\z", "x/z"), ("abc", "abc"), ("x\\y\\z", "x/y/z"), ("a/b", "a/b")],
        ),
    ),
    "records": (
        (
            "last_record",
            "Return the final element. Raise ValueError for an empty input.",
            "s[-1]",
            "s[-1]",
            [([], ValueError), ([0], 0), (["a", "b"], "b"), ([""], "")],
            "if not s:\n        raise ValueError()",
        ),
        (
            "every_other",
            "Select alternate entries, starting at index zero.",
            "s[1::2]",
            "s[::2]",
            [([1, 2, 3], [1, 3]), ([], []), ([0], [0]), (["x", "y", "z", "a"], ["x", "z"])],
        ),
    ),
}


def project(pair, fixed=False):
    files = {"README.txt": "Small command-line tools\n", "unrelated.py": "def noop():\n    return 0\n"}
    imports = ""
    methods = ""
    private = ""
    for module, (fn, doc, bug, good, tests, *guard) in zip(["reader", "output"], pair, strict=True):
        imports += f"from {module} import {fn}\n"
        prefix = f'def {fn}(s):\n    """{doc}"""\n'
        if fixed and guard:
            prefix += "    " + guard[0] + "\n"
        files[module + ".py"] = prefix + "    return " + (good if fixed else bug) + "\n"
        for i, (x, y) in enumerate(tests):
            call = f"{fn}({x!r})"
            if i < 2:
                methods += f"    def test_{fn}_{i}(self):\n"
                if y is ValueError:
                    methods += f"        with self.assertRaises(ValueError):\n            {call}\n"
                else:
                    methods += f"        self.assertEqual({call}, {y!r})\n"
            elif y is ValueError:
                private += f"try: {call}\nexcept ValueError: pass\nelse: raise AssertionError()\n"
            else:
                private += f"assert {call} == {y!r}\n"
    files["tests/test_pipeline.py"] = (
        imports + "import unittest\nclass Pipeline(unittest.TestCase):\n" + methods
    )
    return files, shlex.join(["python3", "-c", imports + private])


def tasks(split, fixed=False):
    for name, pair in (DEV if split == "dev" else TEST).items():
        yield name, *project(pair, fixed)


if __name__ == "__main__":
    for split in ["dev", "test"]:
        for fixed in [False, True]:
            for name, files, hidden in tasks(split, fixed):
                with workspace(files) as root:
                    state = suite(root)
                    assert len(state["failed"]) == (0 if fixed else 2), (name, state)
                    assert (run(root, hidden, report=True)[0] == "0") == fixed, name
        print(split, "broken and repaired fixtures checked")
