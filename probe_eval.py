import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from play import load
from probe import investigate
from query import commands, evaluate
from workspace import workspace


def cases(variant):
    folder = ["export/round7", "cold storage"][variant]
    data = ["plum\nfig\nplum\nlime\nfig\nplum\n", "sea\nred\nred\nsky\njet\nsea\nsky\nsky\n"][variant]
    extra = ["lime\nfig\nfig\nmelon\n", "red\nred\njet\nboat\n"][variant]
    numeric = ["air 12\nice -2\ngas 3\n", "-5 sun\n-12 sky\n-1 sun\n"][variant]
    first, second = folder + "/core.rows", folder + "/aux.rows"
    single = {first: data, "manual.md": "example\n"}
    joined = {**single, second: extra}
    table = {folder + "/values.tbl": numeric, "manual.md": "notes\n"}
    pointer = {**joined, "chosen.ref": [first, second][variant] + "\n"}
    # Each task is worded identically in both workspaces. Targets are independent of the shell.
    yield "distinct", single, "Count distinct lines in the .rows file.", ["3", "4"][variant]
    yield (
        "reverse",
        single,
        "Return the .rows file in reverse line order.",
        ["plum\nfig\nlime\nplum\nfig\nplum", "sky\nsky\nsea\njet\nsky\nred\nred\nsea"][variant],
    )
    yield (
        "stable",
        single,
        "Show each line in the .rows file once, keeping its first occurrence order.",
        ["plum\nfig\nlime", "sea\nred\nsky\njet"][variant],
    )
    yield (
        "frequency",
        single,
        "Which line in the .rows file is most frequent? Output the line alone.",
        ["plum", "sky"][variant],
    )
    yield (
        "common",
        joined,
        "Print the sorted unique lines common to both .rows files.",
        ["fig\nlime", "jet\nred"][variant],
    )
    yield (
        "union",
        joined,
        "Combine both .rows files and display all unique lines alphabetically.",
        ["fig\nlime\nmelon\nplum", "boat\njet\nred\nsea\nsky"][variant],
    )
    yield (
        "exclusive",
        joined,
        "Show sorted unique lines present in exactly one of the .rows files.",
        ["melon\nplum", "boat\nsea\nsky"][variant],
    )
    yield "sum", table, "Find the numeric column in the .tbl file and total it.", ["13", "-18"][variant]
    yield (
        "max",
        table,
        "Get the maximum value of the numeric column of the .tbl file.",
        ["12", "-1"][variant],
    )
    yield (
        "sorted",
        table,
        "Sort the numeric values of the .tbl file from lowest to highest. Output only numbers.",
        ["-2\n3\n12", "-12\n-5\n-1"][variant],
    )
    yield (
        "first",
        pointer,
        "The path in chosen.ref selects a file. Print its first line.",
        ["plum", "red"][variant],
    )
    yield (
        "last",
        pointer,
        "Follow the path inside chosen.ref and return the selected file's final line.",
        ["plum", "boat"][variant],
    )
    yield (
        "length",
        pointer,
        "Count lines in the file whose path is stored in chosen.ref.",
        ["6", "4"][variant],
    )
    # New combinations, outside the demonstration generator.
    yield (
        "shortest",
        single,
        "Print the shortest line of the .rows file, breaking ties alphabetically.",
        ["fig", "jet"][variant],
    )
    yield (
        "below",
        table,
        "How many records in the .tbl file contain a negative number?",
        ["1", "3"][variant],
    )
    yield (
        "follow-distinct",
        pointer,
        "Read the filename in chosen.ref and count unique lines in that file.",
        ["3", "3"][variant],
    )


def audit(v):
    path = ["support/tickets.logx", "new branch/users.logx"][v]
    other = ["archive/requests.logx", "data/run 2.logx"][v]
    data = ["a\nz\nz\nw\nz\ny\n", "pear\napple\npear\nkiwi\nkiwi\n"][v]
    extra = ["b\nz\nk\nw\n", "banana\nkiwi\napple\n"][v]
    base = {path: data, "notes.txt": "ignore\n", "service.conf": "count=88\n"}
    pair = {**base, other: extra}
    link = {**pair, "selected.name": [path, other][v] + "\n"}
    table = {"m/usage.report": ["A 17\nB -3\nC 0\n", "8 red\n-4 gray\n7 green\n"][v], "readme": "C\n"}
    yield "distinct", base, "How many different lines occur in the .logx file?", ["4", "3"][v]
    yield (
        "duplicates",
        base,
        "List repeated lines from the .logx file once per value in alphabetical order.",
        ["z", "kiwi\npear"][v],
    )
    yield "tail", base, "Return the final two lines from the .logx file.", ["z\ny", "kiwi\nkiwi"][v]
    yield (
        "union",
        pair,
        "Merge the .logx files into a sorted list of distinct lines on stdout.",
        ["a\nb\nk\nw\ny\nz", "apple\nbanana\nkiwi\npear"][v],
    )
    yield (
        "common",
        pair,
        "Find common lines in both .logx files. Print each once, sorted.",
        ["w\nz", "apple\nkiwi"][v],
    )
    yield (
        "pointer",
        link,
        "Read the path from selected.name and show the first line of the referenced file.",
        ["a", "banana"][v],
    )
    yield (
        "total",
        table,
        "What is the sum of the column of numbers in the .report file?",
        ["14", "11"][v],
    )
    yield (
        "maximum",
        table,
        "Print the largest number in the numeric column of the .report file.",
        ["17", "8"][v],
    )


def evaluate_suite(model, tok, mode, bound):
    rows = []
    source = audit if mode in ("audit", "audit-direct") else cases
    jobs = [(v, *case) for v in range(2) for case in source(v)]
    if mode == "recovery":
        jobs = [job for job in jobs if job[1] in ("distinct", "common", "max", "last")]
    for start in range(0, len(jobs), 6):
        batch = jobs[start : start + 6]
        with ExitStack() as stack:
            roots = [stack.enter_context(workspace(job[2])) for job in batch]
            tasks = [job[3] for job in batch]
            if mode in ("direct", "audit-direct"):
                results = []
                for root, cmd in zip(roots, commands(model, tok, tasks)):
                    status, out, err = evaluate(root, cmd)
                    results.append(dict(answer=out if status == "0" and not err else None, trace=[cmd]))
            else:
                prior = ["cat yesterday.log"] * len(tasks) if mode == "recovery" else None
                results = investigate(model, tok, roots, tasks, turns=4, prior=prior, bound=bound)
            assert len(results) == len(batch)
            for (v, name, files, task, target), result, root in zip(batch, results, roots):
                answer = result["answer"]
                exact = answer is not None and answer.removesuffix("\n") == target
                if mode == "recovery":
                    assert result["trace"][0]["status"] != "0"
                assert {
                    str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()
                } == files
                rows.append(dict(variant=v, name=name, task=task, target=target, exact=exact, **result))
                print(mode, name, v, exact, flush=True)
    ids = {r["name"] for r in rows}
    both = sorted(n for n in ids if all(r["exact"] for r in rows if r["name"] == n))
    return dict(
        solved=sum(r["exact"] for r in rows),
        attempts=len(rows),
        both=both,
        questions=len(ids),
        wrong=sum(r["answer"] is not None and not r["exact"] for r in rows),
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--mode", choices=["audit", "trained", "recovery", "direct", "audit-direct"], default="audit"
    )
    p.add_argument("--out", type=Path, default=Path("runs/probe.json"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, tok = load(args.adapter)
    result = evaluate_suite(model, tok, args.mode, True)
    with args.out.open("x") as f:
        json.dump(dict(adapter=str(args.adapter), **result), f, indent=2)
    print(args.mode, result["solved"], "/", result["attempts"], flush=True)


if __name__ == "__main__":
    main()
