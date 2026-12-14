import random
import resource
import stat
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import projects
import tasks
import upstream

KINDS = (
    ("logs", "permissions", "replace", "csv", "python") + tasks.TRAIN + projects.TRAIN + upstream.KINDS
)


def coding_task(seed):
    rng = random.Random(seed)
    threshold = rng.randint(-5, 9)
    op = rng.choice(["sum", "count"])
    expr = "sum(x for x in nums if x > limit)" if op == "sum" else "sum(x > limit for x in nums)"
    prompt = (
        f"Fix solve.py. Read integer command-line arguments, then print the {op} "
        f"of the numbers strictly greater than {threshold}. Print 0 if none qualify. "
        "Run python3 solve.py to test. Hidden tests include negatives, duplicates and empty input."
    )
    prefix = f"import sys\nlimit = {threshold}\nnums = list(map(int, sys.argv[1:]))\n"
    cases = [
        [],
        [-99, threshold],
        [threshold + 2] * 2,
        [threshold - 1, threshold + 1],
        [rng.randint(-20, 20) for _ in range(12)],
    ]
    tests = []
    for nums in cases:
        keep = [n for n in nums if n > threshold]
        tests.append((nums, sum(keep) if op == "sum" else len(keep)))
    return prompt, prefix + "print(sum(nums))\n", expr, tests


def test_program(source, tests):
    passed = 0
    for nums, expected in tests:
        # Only the submitted source and this case's inputs enter a fresh sandbox.
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            (root / "solve.py").write_text(source)
            args = " ".join(map(str, nums))
            output = run(root, "python3 -I solve.py " + args)
            passed += output == f"exit=0\nstdout:\n{expected}\n\nstderr:\n"
    return passed


def make_task(seed, kind=None):
    rng = random.Random(seed)
    kind = kind or rng.choice(KINDS)
    tag = rng.randrange(100, 999)
    initial, goal = {}, {}

    if kind == "logs":
        level = rng.choice(["ERROR", "WARN"])
        services = ["api", "cache", "db", "worker"]
        rows = [(rng.choice(["INFO", "WARN", "ERROR"]), rng.choice(services)) for _ in range(60)]
        initial["app.log"] = ("".join(f"{a} {b}\n" for a, b in rows), 0o644)
        counts = "".join(f"{s} {rows.count((level, s))}\n" for s in services)
        goal["counts.txt"] = (counts, None)
        prompt = (
            f"Count {level} lines in app.log by service. Write counts.txt with "
            "one 'service count' line each for api, cache, db, worker in that "
            "order, including zeros. End with a newline. Preserve app.log."
        )

    elif kind == "permissions":
        for i in range(rng.randint(2, 5)):
            name = f"bin/job{tag + i}.sh"
            script = f"#!/bin/bash\necho {tag + i}\n"
            initial[name] = (script, 0o644)
            goal[name] = (script, 0o750)
        initial["bin/notes"] = ("private\n", 0o600)
        prompt = (
            "Use chmod to set the permissions of all bin/*.sh files to octal mode 750. "
            "Preserve contents and leave bin/notes unchanged."
        )

    elif kind == "replace":
        old, new = f"host-{tag}", f"host-{tag + 1}"
        for folder in ["etc", "etc/api", "etc/db/replica"]:
            name = f"{folder}/server.conf"
            body = f"primary={old}\nbackup={old}\nport={rng.randrange(8000, 9000)}\n"
            initial[name] = (body, 0o644)
            goal[name] = (body.replace(old, new), 0o644)
        initial["etc/api/example.txt"] = (old + "\n", 0o644)
        prompt = (
            f"Replace every {old} with {new} in all .conf files under etc recursively. "
            "Preserve other text, file modes and the example file."
        )

    elif kind == "csv":
        rows = [f"{tag + i},{rng.randrange(100)}\n" for i in range(rng.randint(6, 15))]
        broken = [row.replace(",", ";") if i % 3 == 0 else row for i, row in enumerate(rows)]
        initial["data.csv"] = ("id,score\n" + "".join(broken), 0o644)
        goal["data.csv"] = ("id,score\n" + "".join(rows), 0o644)
        prompt = (
            "Repair data.csv in place. Some rows use semicolons instead of commas. "
            "Preserve the header, values, order, newlines and mode."
        )
    elif kind == "python":
        prompt, source, _, _ = coding_task(seed)
        initial["solve.py"] = (source, 0o644)
    elif kind in upstream.KINDS:
        prompt, files, _, _, _ = upstream.fixture(kind, seed)
        initial = {name: (body, 0o644) for name, body in files.items()}
    elif kind in projects.TRAIN + projects.FRESH:
        prompt, files, _, _, _ = projects.project(kind, seed)
        initial = {name: (body, 0o644) for name, body in files.items()}
    else:
        prompt, files, goal, _, _ = tasks.task(kind, seed)
        initial = {name: (body, 0o644) for name, body in files.items()}
    return prompt, initial, goal


def limits():
    # Linux counts processes across the real UID, including other rollout workers.
    hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
    procs = 256 if hard == resource.RLIM_INFINITY else min(256, hard)
    resource.setrlimit(resource.RLIMIT_NPROC, (procs, procs))
    for key, cap in [
        (resource.RLIMIT_AS, 256 << 20),
        (resource.RLIMIT_CPU, 2),
        (resource.RLIMIT_FSIZE, 1 << 20),
        (resource.RLIMIT_CORE, 0),
    ]:
        resource.setrlimit(key, (cap, cap))


def excerpt(stream):
    stream.seek(0)
    data = stream.read(2049)
    return data[:2048].decode(errors="replace") + ("…[truncated]" if len(data) > 2048 else "")


def run(workdir, command, *, report=False, stdin_data=None, overlay=None, capture=False):
    # Only the task directory persists. Never fall back to a host shell.
    args = [
        "bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind" if report else "--bind",
        str(workdir),
        "/work",
        "--chdir",
        "/work",
    ]
    if overlay is not None:
        name, staged = overlay
        assert report and not Path(name).is_absolute() and ".." not in Path(name).parts
        args.extend(["--ro-bind", str(staged), "/work/" + name])
    for name in ("bin", "lib", "lib64", "sbin"):
        if Path("/usr", name).exists():
            args.extend(["--symlink", "usr/" + name, "/" + name])
    # Debian's awk points through /etc/alternatives, outside the mounted /usr.
    awk = Path("/usr/bin/awk").resolve()
    if awk.is_file() and awk.is_relative_to("/usr"):
        args.extend(["--symlink", str(awk), "/etc/alternatives/awk"])
    args.extend(["--", "/bin/bash", "--noprofile", "--norc", "-c", command])
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/work",
        "LC_ALL": "C",
        # Same-size edits within a second otherwise reuse stale timestamp-based bytecode.
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_AUTHOR_NAME": "Learner",
        "GIT_COMMITTER_NAME": "Learner",
        "GIT_AUTHOR_EMAIL": "local@example.invalid",
        "GIT_COMMITTER_EMAIL": "local@example.invalid",
    }
    with TemporaryFile() as out, TemporaryFile() as err:
        try:
            result = subprocess.run(
                args,
                check=False,
                cwd=workdir,
                env=env,
                timeout=2.0,
                preexec_fn=limits,
                stdin=subprocess.DEVNULL if stdin_data is None else None,
                input=stdin_data,
                stdout=out,
                stderr=err,
            )
            status = str(result.returncode)
        except subprocess.TimeoutExpired:
            status = "timeout"
        if report or capture:
            out.seek(0)
            raw = out.read(65537)
            if len(raw) > 65536:
                return "limit", "", "Report exceeded 64 KiB"
            try:
                body = raw.decode()
            except UnicodeDecodeError:
                return "encoding", "", "Report must be UTF-8 text"
            return status, body, excerpt(err)
        return f"exit={status}\nstdout:\n{excerpt(out)}\nstderr:\n{excerpt(err)}"


def read_file(root, name, limit=8192):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        return None, None
    path = root / name
    try:
        # Never follow a model-created link or open a FIFO in the host grader.
        parent = root
        for part in Path(name).parts[:-1]:
            parent = parent / part
            if not stat.S_ISDIR(parent.lstat().st_mode):
                return None, None
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size <= limit:
            return path.read_bytes().decode(), stat.S_IMODE(info.st_mode)
    except (OSError, UnicodeDecodeError):
        return None, None
    return None, None


def check_cases(files, tests):
    results = []
    for command, expected in tests:
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            for name, body in files.items():
                assert Path(name).name == name
                (root / name).write_text(body)
            output = run(root, command)
            results.append((output == f"exit=0\nstdout:\n{expected}\n\nstderr:\n", output))
    return results


def demonstration(env):
    if env.commands:
        return env.commands
    if env.kind == "permissions":
        return ["ls -l bin", "chmod 750 bin/*.sh"]
    if env.kind == "csv":
        return ["head data.csv", "sed -i 's/;/,/g' data.csv"]
    if env.kind == "replace":
        old, _, new = env.prompt.split()[2:5]
        return ["find etc -type f", f"find etc -name '*.conf' -exec sed -i 's/{old}/{new}/g' {{}} +"]
    if env.kind == "logs":
        level = env.prompt.split()[1]
        return [
            "head app.log",
            f"""for s in api cache db worker; do echo "$s $(grep -c "^{level} $s$" app.log)"; done > counts.txt""",
        ]
    expr = coding_task(env.seed)[2]
    return ["cat solve.py", f"sed -i '$cprint({expr})' solve.py"]


class ShellEnv:
    def __init__(self, seed, kind=None, max_turns=4):
        assert max_turns > 0
        self.max_turns = max_turns
        self.turns = 0
        self.seed = seed
        self.kind = kind or random.Random(seed).choice(KINDS)
        self.prompt, initial, self.goal = make_task(seed, self.kind)
        self.commands, self.tests = [], []
        self.checks = []
        self.upstream = None
        if self.kind in upstream.KINDS:
            _, _, self.commands, target, test = upstream.fixture(self.kind, seed)
            self.upstream = (target, test)
        setup = ""
        if self.kind in projects.TRAIN + projects.FRESH:
            _, _, self.commands, setup, self.checks = projects.project(self.kind, seed)
        if self.kind in tasks.ALL:
            _, _, _, self.commands, self.tests = tasks.task(self.kind, seed)
        self.test_scores = {}
        self.initial = initial
        self.tmp = TemporaryDirectory(prefix="bash-rl-", dir="/tmp")
        self.workdir = Path(self.tmp.name)
        for name, (body, mode) in initial.items():
            path = self.workdir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
            path.chmod(mode)
        if setup:
            result = run(self.workdir, setup)
            if not result.startswith("exit=0\n"):
                raise RuntimeError(result)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def grade(self):
        if self.upstream:
            target, test = self.upstream
            body, _ = read_file(self.workdir, target, 500000)
            if body is None or body == self.initial[target][0]:
                return 0.0
            # Restore the trusted tests and dependencies before running submitted code.
            with TemporaryDirectory(dir="/tmp") as tmp:
                root = Path(tmp)
                for name, (original, _) in self.initial.items():
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(body if name == target else original)
                return float(run(root, test).startswith("exit=0\n"))
        if self.checks:
            # Build and mutation tests operate on a fresh source copy.
            copied = any(n == "Makefile" or n.startswith("lib_") for n in self.initial)
            self.passed = 0
            for cmd, expected in self.checks:
                with TemporaryDirectory(dir="/tmp") as tmp:
                    root = self.workdir
                    if copied:
                        root = Path(tmp)
                        for name in self.initial:
                            body, _ = read_file(self.workdir, name, 65536)
                            if body is None:
                                return 0.0
                            (root / name).parent.mkdir(parents=True, exist_ok=True)
                            (root / name).write_text(body)
                    result = run(root, cmd)
                    self.passed += result.startswith(f"exit=0\nstdout:\n{expected}\n\nstderr:\n")
            return float(self.passed == len(self.checks))
        if self.tests:
            files = {k: read_file(self.workdir, k)[0] for k in self.initial}
            if None in files.values():
                self.passed = 0
                return 0.0
            key = tuple(files.values())
            if key not in self.test_scores:
                self.test_scores[key] = sum(ok for ok, _ in check_cases(files, self.tests))
            self.passed = self.test_scores[key]
            if self.passed == len(self.tests):
                return 1.0
            original = {k: v[0] for k, v in self.initial.items()}
            baseline = tuple(original.values())
            if baseline not in self.test_scores:
                self.test_scores[baseline] = sum(ok for ok, _ in check_cases(original, self.tests))
            return 0.2 if self.passed > self.test_scores[baseline] else 0.0
        if self.kind == "python":
            source, _ = read_file(self.workdir, "solve.py")
            if not source:
                self.passed = 0
                return 0.0
            tests = coding_task(self.seed)[3]
            original = self.initial["solve.py"][0]
            if original not in self.test_scores:
                self.test_scores[original] = sum(sum(nums) == y for nums, y in tests)
            if source not in self.test_scores:
                self.test_scores[source] = test_program(source, tests)
            self.passed = self.test_scores[source]
            if self.passed == len(tests):
                return 1.0
            baseline = self.test_scores[original]
            return 0.2 if self.passed > baseline else 0.0
        exact, progress = True, False
        for name, (target, mode) in (self.initial | self.goal).items():
            body, actual_mode = read_file(self.workdir, name)
            correct = body == target and (mode is None or mode == actual_mode)
            exact &= correct
            if name in self.goal:
                progress |= correct
                before = self.initial.get(name, ("", None))[0]
                fixed = set(target.splitlines()) - set(before.splitlines())
                progress |= bool(fixed.intersection((body or "").splitlines()))
        return 1.0 if exact else 0.2 if progress else 0.0

    def progress(self):
        if self.tests:
            return self.passed / len(self.tests)
        if self.checks:
            return self.passed / len(self.checks)
        if self.kind == "python":
            return self.passed / len(coding_task(self.seed)[3])
        if not self.goal:
            return 0.0
        score = 0.0
        for name, (expected, mode) in self.goal.items():
            body, actual = read_file(self.workdir, name)
            if body is None:
                continue
            # Count duplicates and penalize extra output. Exact grading still checks order and bytes.
            want, got = Counter(expected.splitlines()), Counter(body.splitlines())
            overlap = 2 * (want & got).total() / max(1, want.total() + got.total())
            content = 1.0 if body == expected else 0.8 * overlap
            score += content if mode is None else (content + (actual == mode)) / 2
        return score / len(self.goal)

    def training_reward(self, exact, baseline):
        if exact == 1.0:
            return 1.0
        if any(
            read_file(self.workdir, k) != v
            for k, v in self.initial.items()
            if self.goal and k not in self.goal
        ):
            return 0.0
        gain = (self.progress() - baseline) / max(1e-8, 1 - baseline)
        return 0.65 * max(0.0, gain)

    def step(self, command):
        assert self.turns < self.max_turns
        self.turns += 1
        if not command.strip():
            obs = "Invalid or unfinished reply. Send one short Bash command."
        elif "\0" in command or len(command.encode()) > 32000:
            obs = "Invalid command (NUL or too long)"
        else:
            obs = run(self.workdir, command)
        reward = self.grade()
        if self.checks:
            obs += f"\nProject checks passed {self.passed}/{len(self.checks)}"
        elif self.kind == "python":
            obs += f"\nHidden tests passed {self.passed}/5"
        elif self.tests:
            obs += f"\nHidden tests passed {self.passed}/{len(self.tests)}"
        return obs, reward, reward == 1.0 or self.turns == self.max_turns


if __name__ == "__main__":
    with ShellEnv(42, "permissions") as env:
        print(env.prompt)
        assert env.grade() == 0.0
        obs, reward, done = env.step('ls -l bin; chmod 750 "$(ls bin/*.sh | head -1)"')
        print(obs)
        assert reward == 0.2 and not done
        obs, reward, done = env.step("chmod 750 bin/*.sh")
        assert reward == 1.0 and done, obs
        print("Solved in", env.turns, "turns")
