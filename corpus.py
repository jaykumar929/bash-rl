import argparse
import hashlib
import json
import random
import shlex
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from env import KINDS, ShellEnv, demonstration, read_file

SHELL = (
    "Solve the Linux task by running one Bash command per reply. "
    "Output only the command, without explanation or Markdown. "
    "You have at most 4 replies. Files persist, shell variables and cwd reset. "
    "You start in /work. The task ends automatically when solved."
)
PYTHON = (
    "You are a Python programmer. Return only complete executable Python 3 source. "
    "Use the standard library. No Markdown or explanation."
)


def build(job):
    kind, seed = job
    rng = random.Random(seed)
    with ShellEnv(seed, kind, 4) as env:
        commands = demonstration(env)
        last = commands[-1]
        # Read real option descriptions in the same Linux environment as the action.
        tool = last.split()[0]
        if rng.random() < 0.32 and tool in {
            "grep",
            "sed",
            "sort",
            "find",
            "tar",
            "cut",
            "dpkg-deb",
            "make",
            "git",
            "comm",
            "join",
            "paste",
            "head",
        }:
            commands.insert(0, f"{tool} --help 2>&1 | head -8")
        elif len(commands) == 2 and not env.tests and not env.checks and rng.random() < 0.35:
            commands = commands[1:]
        messages = [("system", SHELL), ("user", env.prompt)]
        for cmd in commands:
            assert "\n" not in cmd, cmd
            obs, reward, done = env.step(cmd)
            messages.append(("assistant", cmd))
            if done:
                break
            messages.append(
                (
                    "user",
                    f"Shell result:\n{obs[:1000]}\nTask still incomplete. {env.prompt}\nReply with just the next Bash command.",
                )
            )
        if reward != 1:
            raise RuntimeError((kind, seed, cmd, obs))
        records = [("shell", messages)]
        if env.tests or kind == "python":
            files = {n: v[0] for n, v in env.initial.items()}
            for name in sorted(files, key=lambda n: n != "stats.py"):
                source = read_file(env.workdir, name)[0]
                context = "\n".join(f"{k}\n{v}" for k, v in files.items())
                prompt = f"Project files\n{context}\nTask: {env.prompt}\nWrite the entire corrected {name} only."
                records.append(
                    ("program", [("system", PYTHON), ("user", prompt), ("assistant", source.rstrip())])
                )
                files[name] = source
        if kind in ("pipeline", "json-lines"):
            import ast

            action = shlex.split(last)
            script = ast.literal_eval(action[2][5:-1])
            script = script.replace(
                "for k in sorted(g): print(k,",
                "with open('summary.txt','w') as out:\n for k in sorted(g): print(k,",
            )
            script = script.rstrip()[:-1] + ",file=out)"
            with ShellEnv(seed, kind) as fresh:
                obs, r, _ = fresh.step("python3 -c " + shlex.quote(script))
                if r != 1:
                    raise RuntimeError((kind, seed, obs))
            filename = next(iter(env.initial))
            preview = env.initial[filename][0][:240]
            prompt = f"Current directory, with file previews:\n{filename}\n{preview}\nTask: {env.prompt}\nWrite a Python script that performs this task now."
            records.append(("program", [("system", PYTHON), ("user", prompt), ("assistant", script)]))
        return [{"kind": kind, "seed": seed, "mode": mode, "messages": msgs} for mode, msgs in records]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument(
        "--count",
        type=int,
        default=2048,
        help="Distinct verified shell trajectories, plus program examples",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    assert args.count >= len(KINDS)
    rng = random.Random(3197)
    seen = set()
    counts = Counter()
    families = Counter()
    args.path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume:
        for line in args.path.read_text().splitlines():
            r = json.loads(line)
            seen.add(hashlib.sha256(json.dumps(r["messages"]).encode()).digest())
            counts[r["mode"]] += 1
            families[r["kind"]] += 1
            done.add((r["kind"], r["seed"]))
        rng.seed(3197 + len(done))
    with args.path.open("a" if args.resume else "x") as out, ProcessPoolExecutor(args.workers) as pool:
        while counts["shell"] < args.count:
            kinds = list(KINDS)
            if counts["shell"] >= len(KINDS):
                kinds += ["pipeline", "json-lines"] * 8
            rng.shuffle(kinds)
            jobs = [(k, rng.randrange(2**31)) for k in kinds]
            for records in pool.map(build, jobs):
                for record in records:
                    key = hashlib.sha256(json.dumps(record["messages"]).encode()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    print(json.dumps(record), file=out)
                    counts[record["mode"]] += 1
                    families[record["kind"]] += 1
                if counts["shell"] >= args.count:
                    break
            out.flush()
            print(dict(counts), len(families), "families", flush=True)
    assert set(families) == set(KINDS)


if __name__ == "__main__":
    main()
