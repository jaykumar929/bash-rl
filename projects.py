import json
import random
import shlex
import sysconfig
from pathlib import Path

TRAIN = (
    "git-stage",
    "git-restore",
    "git-branch",
    "git-ignore",
    "git-recover",
    "make-report",
    "make-test",
    "deb-build",
    "deb-inspect",
    "deb-extract",
    "stdlib-bisect",
    "stdlib-glob",
    "stdlib-wrap",
    "unit-repair",
    "package-import",
    "pipeline",
    "json-lines",
    "config-migrate",
    "test-author",
    "archive",
)
FRESH = ("audit-git", "audit-build", "audit-json", "audit-package", "audit-tests")


def project(kind, seed):
    rng = random.Random(seed)
    tag = rng.randrange(10000, 99999)
    name = rng.choice(["ledger", "atlas", "metrics", "catalog", "delta", "report"])
    base = f"{name}{tag}"
    version = f"{rng.randrange(1, 10)}.{rng.randrange(10)}.{rng.randrange(10)}"
    setup = ""
    files, checks = {}, []
    if kind.startswith("git-") or kind == "audit-git":
        path = base + ".txt"
        files = {path: "original\n", "notes.txt": "draft\n"}
        setup = f"git init -q && git add {path} && git commit -qm initial"
        if kind == "git-stage":
            setup += f" && echo {tag} >> {path}"
            prompt = f"Stage only the current edit to {path}. Leave notes.txt untracked. Do not commit."
            commands = ["git status --short", f"git add -- {path}"]
            checks = [
                ("git diff --cached --name-only", path),
                (f"git show :{path}", "original\n" + str(tag)),
                ("git rev-list --count HEAD", "1"),
            ]
        elif kind == "git-restore":
            setup += f" && echo damaged > {path}"
            prompt = f"Restore the tracked {path} from HEAD. Keep the untracked notes.txt intact."
            commands = ["git diff", f"git restore -- {path}"]
            checks = [(f"cat {path}", "original"), ("git status --short", "?? notes.txt")]
        elif kind == "git-branch":
            prompt = f"Create and switch to a new branch feature/{base} from HEAD. Preserve the files."
            commands = ["git branch", f"git switch -c feature/{base}"]
            checks = [("git branch --show-current", "feature/" + base), (f"cat {path}", "original")]
        elif kind == "git-ignore":
            suffix = rng.choice(["cache", "tmp", "trace", "bak"])
            files[f"sample.{suffix}"] = "local\n"
            prompt = f"Ignore all *.{suffix} files using .gitignore. Keep the files on disk and leave notes.txt visible."
            commands = ["git status --short", f"echo '*.{suffix}' >> .gitignore"]
            checks = [
                (
                    f"git check-ignore sample.{suffix} nested/test.{suffix}",
                    f"sample.{suffix}\nnested/test.{suffix}",
                ),
                (f"cat sample.{suffix}", "local"),
                ("git ls-files --others --exclude-standard -- notes.txt", "notes.txt"),
            ]
        elif kind == "git-recover":
            setup += f" && echo new > {path} && git commit -qam update"
            prompt = f"Save the previous commit's version of {path} in previous.txt. Leave HEAD and the current file untouched."
            commands = ["git log --oneline -2", f"git show HEAD~1:{path} > previous.txt"]
            checks = [
                ("cat previous.txt", "original"),
                (f"cat {path}", "new"),
                ("git rev-list --count HEAD", "2"),
            ]
        else:
            setup += f" && echo {tag} >> {path} && git add {path} notes.txt"
            prompt = f"Unstage notes.txt, then commit just the change to {path} with message 'refresh {base}'. Keep notes.txt."
            commands = [
                "git status --short",
                f"git restore --staged notes.txt && git commit -qm 'refresh {base}'",
            ]
            checks = [
                ("git log -1 --format=%s", "refresh " + base),
                ("git diff --name-only HEAD~ HEAD", path),
                (f"git show HEAD:{path}", "original\n" + str(tag)),
            ]
        checks.append(("cat notes.txt", "draft"))

    elif kind in ("make-report", "audit-build"):
        src = base + ".in"
        target = name + ".out"
        cmd = "sort -u" if kind == "make-report" else "sort -nr"
        data = [rng.randrange(1, 100) for _ in range(16)]
        files = {
            src: "".join(f"{x}\n" for x in data),
            "Makefile": f"{target}: missing.in\n\tcat $< > $@\n",
        }
        desc = (
            "unique lines in ASCII order"
            if kind == "make-report"
            else "integers descending, retaining duplicates"
        )
        prompt = f"Repair Makefile so make {target} builds {target} from {src} with {desc}. It must rebuild after input changes."
        recipe = f"{target}: {src}\\n\\t{cmd} $< > $@\\n"
        commands = ["cat Makefile && make " + target, f"printf '{recipe}' > Makefile && make {target}"]
        output = (
            sorted(set(map(str, data)))
            if kind == "make-report"
            else list(map(str, sorted(data, reverse=True)))
        )
        checks = [
            (f"make -s {target} && cat {target}", "\n".join(output)),
            (
                f"printf '2\\n11\\n11\\n' > {src} && touch -d '2 minutes ago' {target} && make -s {target} && cat {target}",
                "11\n2" if kind == "make-report" else "11\n11\n2",
            ),
        ]

    elif kind.startswith("deb-") or kind == "audit-package":
        control = f"Package: {base}\nVersion: {version}\nArchitecture: all\nMaintainer: Local <test@example.invalid>\nDescription: offline fixture\n"
        payload = f"usr/share/{base}/version.txt"
        files = {"pkg/DEBIAN/control": control, "pkg/" + payload: version + "\n"}
        build = "dpkg-deb --root-owner-group -b pkg local.deb"
        if kind == "deb-build":
            prompt = "Build local.deb from pkg with root ownership metadata. Preserve the version and payload."
            commands = ["dpkg-deb --help | head", build]
            checks = [
                ("dpkg-deb -f local.deb Version", version),
                ("dpkg-deb --fsys-tarfile local.deb | tar -xO ./" + payload, version),
                ("dpkg-deb -c local.deb | awk '{print $2}' | sort -u", "root/root"),
            ]
        else:
            setup = build + " && mv pkg /tmp/source"
            if kind == "deb-inspect":
                prompt = "Read the version from local.deb without installing it. Write only that value to version.txt."
                commands = ["dpkg-deb -I local.deb", "dpkg-deb -f local.deb Version > version.txt"]
                checks = [("cat version.txt", version)]
            elif kind == "deb-extract":
                prompt = "Extract the data from local.deb under extracted/ without installing it."
                commands = ["dpkg-deb -c local.deb", "dpkg-deb -x local.deb extracted"]
                checks = [("cat extracted/" + payload, version)]
            else:
                prompt = "Without installing local.deb, write its package name and version separated by one space to identity.txt."
                commands = [
                    "dpkg-deb -I local.deb",
                    'echo "$(dpkg-deb -f local.deb Package) $(dpkg-deb -f local.deb Version)" > identity.txt',
                ]
                checks = [("cat identity.txt", base + " " + version)]

    elif kind.startswith("stdlib-"):
        # Mutate the installed CPython implementation. Keep upstream source local.
        lib = Path(sysconfig.get_path("stdlib"))
        if kind == "stdlib-bisect":
            source = (lib / "bisect.py").read_text().split("from _bisect import")[0].rsplit("try:", 1)[0]
            good, bad = "if a[mid] < x:", "if a[mid] <= x:"
            cases = [
                ("bisect_left([1,2,2,4],2)", 1),
                ("bisect_left([],1)", 0),
                (f"bisect_left([{tag},{tag}],{tag})", 0),
            ]
        elif kind == "stdlib-glob":
            source = (lib / "fnmatch.py").read_text()
            good, bad = "return match(name) is not None", "return match(name) is None"
            cases = [
                ("fnmatchcase('a.log','*.log')", True),
                ("fnmatchcase('a.csv','*.log')", False),
                (f"fnmatchcase('{base}','{name}*')", True),
            ]
        else:
            source = (lib / "textwrap.py").read_text()
            good, bad = "return w.wrap(text)", "return w.wrap(text)[::-1]"
            cases = [
                ("wrap('one two',3)", ["one", "two"]),
                ("wrap('',5)", []),
                (f"wrap('{name} {tag}',7)", [name, str(tag)]),
            ]
        assert good in source
        module = "lib_" + base
        path = module + ".py"
        files = {
            path: source.replace(good, bad, 1),
            "test_public.py": f"import {module} as m\nassert m.{cases[0][0]} == {cases[0][1]!r}\n",
        }
        prompt = f"Fix the regression in {path}, a local CPython source fixture. Run python3 test_public.py and inspect the implementation. Preserve the API."
        commands = [
            "python3 test_public.py",
            f"grep -nF {shlex.quote(bad.split('(')[0])} {path} | head",
            f"sed -i {shlex.quote('s|' + bad.replace('[', r'\[').replace('*', r'\*') + '|' + good + '|')} {path} && python3 test_public.py",
        ]
        for expr, expected in cases:
            checks.append(
                (
                    "python3 -B -c " + shlex.quote(f"import {module} as m; print(repr(m.{expr}))"),
                    repr(expected),
                )
            )

    elif kind in ("unit-repair", "make-test", "package-import", "audit-tests", "test-author"):
        factor = rng.randrange(2, 30)
        files = {
            f"{name}/__init__.py": "from .calc import scale\n",
            f"{name}/calc.py": f"def scale(x):\n    return x * {factor}\n",
            "test_calc.py": f"import unittest\nfrom {name} import scale\nclass Tests(unittest.TestCase):\n    def test_scale(self):\n        self.assertEqual(scale(3), {3 * factor})\n",
            "Makefile": "test:\n\tpython3 -m unittest discover\n",
        }
        verify = "python3 -m unittest discover"
        if kind == "unit-repair":
            files[f"{name}/calc.py"] = f"def scale(x):\n    return x + {factor}\n"
            prompt = f"Fix {name}.scale so it multiplies by {factor}. Keep tests intact."
            edit = f"sed -i 's/x +/x */' {name}/calc.py"
        elif kind == "make-test":
            files["Makefile"] = "test:\n\tpython3 missing.py\n"
            prompt = "Fix make test so it runs unittest discovery and propagates failures."
            edit = "sed -i 's/missing.py/-m unittest discover/' Makefile"
            verify = "make test"
        elif kind == "package-import":
            files[f"{name}/__init__.py"] = "from calc import scale\n"
            prompt = f"Repair the import in the {name} Python package. Expose scale at package level and make the test suite pass."
            edit = f"sed -i 's/from calc/from .calc/' {name}/__init__.py"
        elif kind == "test-author":
            files["test_calc.py"] = "import unittest\n"
            prompt = f"Write a unittest in test_calc.py for {name}.scale(x), which multiplies by {factor}. Catch an addition bug. Leave the package intact."
            body = f"import unittest\\nfrom {name} import scale\\nclass Tests(unittest.TestCase):\\n    def test_scale(self):\\n        self.assertEqual(scale(3), {3 * factor})\\n"
            edit = f"printf '{body}' > test_calc.py"
        else:
            files[f"{name}/__init__.py"] = "from missing import scale\n"
            files[f"{name}/calc.py"] = f"def scale(x):\n    return x - {factor}\n"
            prompt = f"Restore the public {name}.scale import and its multiplication by {factor}. Keep tests intact."
            edit = f"echo 'from .calc import scale' > {name}/__init__.py && sed -i 's/x -/x */' {name}/calc.py"
        commands = [verify, "cat Makefile test_calc.py " + name + "/*.py", edit + " && " + verify]
        checks = [
            (verify + " >/dev/null 2>&1 && echo ok", "ok"),
            (
                "python3 -c " + shlex.quote(f"from {name} import scale; print(scale(-7))"),
                str(-7 * factor),
            ),
        ]
        if kind in ("make-test", "test-author"):
            checks.append(
                (
                    f"sed -i 's/x \\*/x +/' {name}/calc.py && if {verify} >/dev/null 2>&1; then echo missed; else echo caught; fi",
                    "caught",
                )
            )
        if kind != "test-author":
            checks.insert(0, ("cat test_calc.py", files["test_calc.py"].rstrip("\n")))

    elif kind == "archive":
        files = {f"src/{base}.txt": version + "\n", "src/skip.tmp": "ignore\n"}
        prompt = "Create output.tar.gz containing only the .txt files in src, with src/ paths. Preserve the originals."
        commands = ["tar --help | head", "tar -czf output.tar.gz src/*.txt"]
        checks = [
            ("tar -tzf output.tar.gz", f"src/{base}.txt"),
            (f"tar -xOzf output.tar.gz src/{base}.txt", version),
        ]
    elif kind == "config-migrate":
        files = {f"conf/{base}.ini": f"# port=0\nport={tag}\nmode=prod\n"}
        prompt = f"Change only the active port in conf/{base}.ini to {tag + 1}. Preserve comments."
        commands = [f"cat conf/{base}.ini", f"sed -i 's/^port=.*/port={tag + 1}/' conf/{base}.ini"]
        checks = [(f"cat conf/{base}.ini", f"# port=0\nport={tag + 1}\nmode=prod")]
    else:
        # Compose independent parsing, filtering, aggregation and ordering choices.
        key = rng.choice(["city", "team", "service", "region"])
        field = rng.choice(["cost", "latency", "size", "score"])
        cutoff = rng.randint(-10, 45)
        op = rng.choice(["sum", "max", "count"])
        data = [
            {key: rng.choice(["red", "green", "blue", "gold"]), field: rng.randint(-15, 80)}
            for _ in range(45)
        ]
        filename = base + (".tsv" if kind == "pipeline" else ".jsonl")
        if kind == "pipeline":
            body = "".join(f"{r[key]}\t{r[field]}\n" for r in data)
            reader = "((k,int(v)) for k,v in (line.split() for line in open(" + repr(filename) + ")))"
            fmt = f"tab-separated {key} then integer {field}, no header"
        else:
            body = "".join(json.dumps(r) + "\n" for r in data)
            reader = f"((r['{key}'],r['{field}']) for r in map(json.loads,open('{filename}')))"
            fmt = "one JSON object per line"
        files = {filename: body}
        if kind == "audit-json":
            op = "min"
        groups = {}
        for row in data:
            if row[field] >= cutoff:
                groups.setdefault(row[key], []).append(row[field])
        fn = {"count": len, "sum": sum, "max": max, "min": min}[op]
        answer = "\n".join(f"{k} {fn(groups[k])}" for k in sorted(groups))
        expr = "len" if op == "count" else op
        code = f"import json\nrows={reader}\ng={{}}\nfor k,v in rows:\n if v>={cutoff}: g.setdefault(k,[]).append(v)\nfor k in sorted(g): print(k,{expr}(g[k]))"
        prompt = f"Read {filename} ({fmt}). Keep {field} >= {cutoff}. For each remaining {key} compute {op} of {field}. Write 'key value' lines sorted by key to summary.txt."
        commands = [
            f"head -3 {filename}",
            "python3 -c " + shlex.quote("exec(" + repr(code) + ")") + " > summary.txt",
        ]
        checks = [("cat summary.txt", answer)]
    return prompt, files, commands, setup, checks
