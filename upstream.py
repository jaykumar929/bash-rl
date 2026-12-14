import random
import shlex
from functools import lru_cache

from sources import CACHE

KINDS = (
    "upstream-take",
    "upstream-nth",
    "upstream-last",
    "upstream-name",
    "upstream-normal",
    "upstream-version",
)


@lru_cache(maxsize=2)
def tree(release):
    root = CACHE / release
    if not root.exists():
        raise FileNotFoundError("Run python sources.py to cache the pinned source distributions.")
    files = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.stat().st_size > 500000:
            continue
        if p.suffix in (".py", ".toml", ".cfg", ".rst") or p.name.startswith("LICENSE"):
            files[p.relative_to(root).as_posix()] = p.read_text()
    return files


def fixture(kind, seed):
    rng = random.Random(seed)
    delta = rng.randint(1, 9)
    if kind in KINDS[:3]:
        files = tree("more-itertools-10.5.0").copy()
        module, case, good, bad = {
            "upstream-take": (
                "recipes",
                "TakeTests",
                "list(islice(iterable, n))",
                f"list(islice(iterable, n + {delta}))",
            ),
            "upstream-nth": (
                "recipes",
                "NthTests",
                "islice(iterable, n, None)",
                f"islice(iterable, n + {delta}, None)",
            ),
            "upstream-last": (
                "more",
                "LastTests",
                "return iterable[-1]",
                f"return iterable[{delta - 1}]",
            ),
        }[kind]
        target = f"more_itertools/{module}.py"
        test = f"python3 -B -m unittest tests.test_{module}.{case}"
        issue = f"the {case} regression in more-itertools"
    else:
        files = tree("packaging-24.2").copy()
        module, good, bad, assertions = {
            "upstream-name": (
                "utils",
                '.sub("-", name).lower()',
                f'.sub("_{delta}", name).upper()',
                "from packaging.utils import canonicalize_name as f; assert f('My..PKG_name')=='my-pkg-name' and f('A')=='a'",
            ),
            "upstream-normal": (
                "utils",
                "_normalized_regex.match(name) is not None",
                f"len(name) > {delta}",
                "from packaging.utils import is_normalized_name as f; assert f('a') and not f('Not_Normalized')",
            ),
            "upstream-version": (
                "version",
                "self.release[1] if len(self.release) >= 2 else 0",
                f"self.release[0] if len(self.release) >= 2 else {delta}",
                "from packaging.version import Version as V; assert V('2.7.1').minor==7 and V('9').minor==0",
            ),
        }[kind]
        target = f"src/packaging/{module}.py"
        files["regression.py"] = "import sys\nsys.path.insert(0,'src')\n" + assertions + "\n"
        test = "python3 -B regression.py"
        issue = f"the {kind.split('-')[-1]} regression in packaging"
    assert good in files[target]
    files[target] = files[target].replace(good, bad, 1)
    prompt = f"Repair {issue}. Edit {target} only. Reproduce using {test} and rerun after the fix."
    patch = f"from pathlib import Path; p=Path({target!r}); p.write_text(p.read_text().replace({bad!r},{good!r},1))"
    commands = [
        test,
        f"grep -nF {shlex.quote(bad)} {target}",
        shlex.join(["python3", "-c", patch]) + " && " + test,
    ]
    return prompt, files, commands, target, test
