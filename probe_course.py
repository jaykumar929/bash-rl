import argparse
import json
import random
import shlex
from collections import Counter
from pathlib import Path

from probe import BOUND, SYSTEM, step
from workspace import workspace

FIND = "find . -type f | sort"


def lines(values):
    return "".join(f"{v}\n" for v in values)


def lesson(seed, varied=False):
    rng = random.Random(seed)
    kind = seed % 18
    folder = rng.choice(["daily", "inputs", "data", "old jobs", "var/export", "work"])
    name = rng.choice(["items", "nodes", "region", "teams", "events", "queue"]) + str(
        rng.randrange(10, 999)
    )
    stem = folder + "/" + name
    ext = rng.choice([".lst", ".txt", ".dat", ".list"])
    if varied:
        folder = rng.choice(
            ["night shift", "space here", "archive/jan", "project/run", "staging", "big list"]
        )
        name = rng.choice(["cities", "books", "zones", "samples", "alpha", "green", "tasks"])
        stem = folder + "/" + name
        ext = rng.choice([".out", ".words", ".tsv", ".info", ".values", ".set", ".log", ".ts"])
    file = stem + ext
    q = shlex.quote("./" + file)
    a, b, c, d, e = rng.sample(["tea", "pear", "lake", "cat", "tree", "star", "sand", "oak"], 5)
    xs = [b, a, b, c, a, a, d]
    ys = [e, b, c, b]
    files = {file: lines(xs), "readme.md": "Run notes\n"}
    if varied:
        files["notes.txt"] = "Other data\n"
    probes = [FIND]
    if varied:
        probes = [f"find . -type f -name '*{ext}' | sort"]
    label = f"the {ext} file"
    if kind < 8:
        jobs = [
            (f"How many distinct lines are in {label}?", f"sort -u {q} | wc -l", [len(set(xs))]),
            (
                f"Print the repeated lines of {label} once each in sorted order.",
                f"sort {q} | uniq -d",
                sorted(k for k, v in Counter(xs).items() if v > 1),
            ),
            (
                f"Remove duplicate lines from {label} on stdout, preserving original order.",
                "awk '!seen[$0]++' " + q,
                list(dict.fromkeys(xs)),
            ),
            (f"Print {label} in reverse line order.", f"tac {q}", xs[::-1]),
            (f"Show the last two lines of {label}.", f"tail -n 2 {q}", xs[-2:]),
            (
                f"Which line occurs most often in {label}? Print just the line.",
                "sort " + q + " | uniq -c | sort -rn | head -n 1 | awk '{print $2}'",
                [a],
            ),
            (f"Print {label} sorted alphabetically with repetitions.", f"sort {q}", sorted(xs)),
            (
                f"List the unique lines of {label} in descending order.",
                f"sort -ru {q}",
                sorted(set(xs), reverse=True),
            ),
        ]
        task, cmd, target = jobs[kind]
    elif kind < 11:
        other = stem + "-extra" + ext
        if varied:
            other = folder + "/" + rng.choice(["beta", "other", "backup"]) + ext
        files[other] = lines(ys)
        p = shlex.quote("./" + other)
        if kind == 8:
            task = f"Find the common lines in the two {ext} files. Print sorted unique lines."
            # Process substitution requires /dev/fd, absent in the sandbox.
            cmd = f"(sort -u {p} && sort -u {q}) | sort | uniq -d"
            target = sorted(set(xs) & set(ys))
        elif kind == 9:
            task = f"Merge both {ext} files on stdout, sorting and removing duplicates."
            cmd = f"sort -u {p} {q}"
            target = sorted(set(xs) | set(ys))
        else:
            task = f"List lines that appear in just one of the two {ext} files, sorted and unique."
            cmd = f"(sort -u {p} && sort -u {q}) | sort | uniq -u"
            target = sorted(set(xs) ^ set(ys))
    elif kind < 15:
        nums = rng.sample(range(-7, 99), len(xs))
        col = rng.choice([1, 2])
        records = [f"{n} {s}" if col == 1 else f"{s} {n}" for n, s in zip(nums, xs)]
        files[file] = lines(records)
        probes.append(f"head -n 3 {q}")
        if kind == 11:
            task = f"Sum the numeric column in {label}. Inspect the layout first."
            cmd, target = f"awk '{{s+=${col}}} END {{print s+0}}' {q}", [sum(nums)]
        elif kind == 12:
            task = f"What is the biggest number in the numeric field of {label}?"
            cmd, target = f"awk '{{print ${col}}}' {q} | sort -n | tail -n 1", [max(nums)]
        elif kind == 13:
            task = f"List the distinct words in the non-numeric column of {label} alphabetically."
            cmd, target = f"awk '{{print ${3 - col}}}' {q} | sort -u", sorted(set(xs))
        else:
            task = f"Print the numeric column of {label} in ascending order."
            cmd, target = f"awk '{{print ${col}}}' {q} | sort -n", sorted(nums)
    else:
        marker = rng.choice(["active.txt", "source", "pointer", "current.ref"])
        if varied:
            marker = rng.choice(["here.link", "target.txt", "location.ref", "choice", "current.path"])
        alternate = "other/" + name + ext
        files[alternate] = lines(ys)
        if rng.randrange(2):
            file, xs = alternate, ys
        files[marker] = file + "\n"
        q = shlex.quote(file)
        probes = ["cat " + marker]
        if kind == 15:
            task = f"{marker} contains a file path. Print the first line of that file."
            cmd, target = f"head -n 1 {q}", xs[:1]
        elif kind == 16:
            task = f"Read the path in {marker} and print the last line of the file it points to."
            cmd, target = f"tail -n 1 {q}", xs[-1:]
        else:
            task = f"How many lines are in the file named by {marker}?"
            cmd, target = f"wc -l < {q}", [len(xs)]
    if varied:
        task = [
            f"Count unique lines of {label}.",
            f"Which lines occur more than once in {label}? Show sorted values once each.",
            f"Display distinct lines from {label} in first-seen order.",
            f"Reverse the order of lines in {label}.",
            f"Print the final two records in {label}.",
            f"Return only the most frequent line in {label}.",
            f"Sort {label} on stdout without dropping any rows.",
            f"Deduplicate {label} and display in reverse alphabetical order.",
            f"Which lines are shared by the two {ext} files? Output sorted distinct lines.",
            f"Give me the sorted union of the {ext} files without repetitions.",
            f"Print sorted unique lines in one {ext} file but not both.",
            f"Add up the numeric field of {label}.",
            f"What's the maximum in the column containing numbers in {label}?",
            f"Show unique text values of {label} from the word column, sorted.",
            f"Show only numbers from {label} sorted numerically lowest first.",
            "Use {} as a pointer to another file and read the first line.",
            "Print the final line of the file referenced by {}.",
            "Read {} to locate the file, then give its line count.",
        ][kind]
        if kind >= 15:
            task = task.format(marker)
        if seed % 5 == 1:
            task = "Please " + task[0].lower() + task[1:]
    return task, files, probes, cmd, lines(target)


def example(seed, varied=False):
    task, files, probes, cmd, target = lesson(seed, varied)
    messages = [("system", BOUND if varied else SYSTEM), ("user", task)]
    state = dict(trace=[], answer=None, bound=varied)

    def bind(text):
        for key, path in state.get("files", {}).items():
            for token in (path, path.removeprefix("./")):
                text = text.replace(shlex.quote(token), f'"${key}"')
        return text

    with workspace(files) as root:
        if seed % 4 == 0:
            bad = "LOOK cat " + random.Random(seed).choice(["missing.txt", "latest.csv", "data.list"])
            obs = step(root, state, bad)
            assert state["trace"][-1]["status"] != "0"
            messages += [("attempt", bad), ("user", obs)]
        for probe in probes:
            action = "LOOK " + bind(probe)
            obs = step(root, state, action)
            assert state["trace"][-1]["status"] == "0"
            messages += [("assistant", action), ("user", obs)]
        if varied and seed % 4 == 1:
            bad = "ANSWER wc -l < readme.md"
            obs = step(root, state, bad, 'test "$(cat)" = ' + shlex.quote(target.rstrip("\n")))
            assert state["answer"] is None
            messages += [("attempt", bad), ("user", obs)]
        elif seed % 9 == 1:
            bad = "ANSWER wc -l < missing.txt"
            obs = step(root, state, bad)
            assert state["trace"][-1]["status"] != "0"
            messages += [("attempt", bad), ("user", obs)]
        action = "ANSWER " + bind(cmd)
        step(root, state, action)
        assert state["answer"] == target, (seed, state, target)
        messages.append(("assistant", action))
    return dict(mode="probe", kind="shell-search", seed=seed, messages=messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--varied", action="store_true")
    varied = parser.parse_args().varied
    dest = Path("runs/probe") / ("varied.jsonl" if varied else "train.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(93600, 93960) if varied else range(90000, 90360):
        rows.append(example(seed, varied))
        if len(rows) % 60 == 0:
            print(len(rows), "verified", flush=True)
    with dest.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
