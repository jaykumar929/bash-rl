import json
import math
import random
import shlex
from collections import Counter
from itertools import accumulate

import workflows


def lines(items):
    return "".join(f"{x}\n" for x in items)


def shell_tasks(rng):
    n = rng.randint(2, 5)
    names = ["cedar", "pine", "ash", "elm", "oak", "birch"]
    words = rng.choices(names, k=21) + names
    nums = [rng.randint(-25, 70) for _ in range(24)]
    pairs = list(zip(words, nums))
    text = lines(words)
    numbers = lines(nums)
    table = lines(f"{w} {v}" for w, v in pairs)
    a, b = sorted(set(words[:12])), sorted(set(words[12:]))
    a = sorted(set(a) - {"oak"} | {"ash", "elm"})
    b = sorted(set(b) - {"ash"} | {"oak", "elm"})
    sets = {"a": lines(a), "b": lines(b)}
    counts = Counter(words)
    target = rng.choice(names)
    spaced = lines("  " + w + "   " for w in words)
    return {
        "unique": (
            {"words": text},
            "List distinct words in ASCII order",
            "sort -u words",
            lines(sorted(counts)),
        ),
        "stable": (
            {"words": text},
            "Deduplicate words keeping first occurrence order",
            "awk '!seen[$0]++' words",
            lines(dict.fromkeys(words)),
        ),
        "frequency": (
            {"words": text},
            "Count each word as 'word count', sorted by word",
            "sort words | uniq -c | awk '{print $2,$1}'",
            lines(f"{w} {counts[w]}" for w in sorted(counts)),
        ),
        "match": (
            {"words": text},
            f"Count exact occurrences of {target}",
            f"grep -cx {target} words",
            f"{counts[target]}\n",
        ),
        "reverse": ({"words": text}, "Reverse line order", "tac words", lines(reversed(words))),
        "top": (
            {"nums": numbers},
            f"Print the largest {n} numbers descending with duplicates",
            f"sort -nr nums | head -{n}",
            lines(sorted(nums, reverse=True)[:n]),
        ),
        "total": (
            {"nums": numbers},
            "Sum all integers",
            "awk '{s+=$1} END{print s}' nums",
            f"{sum(nums)}\n",
        ),
        "running": (
            {"nums": numbers},
            "Print the cumulative sum after each line",
            "awk '{s+=$1;print s}' nums",
            lines(accumulate(nums)),
        ),
        "positive": (
            {"nums": numbers},
            f"Keep values strictly greater than {n} in input order",
            f"awk '$1>{n}' nums",
            lines(x for x in nums if x > n),
        ),
        "stride": (
            {"words": text},
            f"Keep every {n}th line starting at line {n}",
            f"awk 'NR%{n}==0' words",
            lines(words[n - 1 :: n]),
        ),
        "number": (
            {"words": text},
            "Prefix each line with its one-based number and a space",
            "awk '{print NR,$0}' words",
            lines(f"{i} {w}" for i, w in enumerate(words, 1)),
        ),
        "trim": (
            {"raw": spaced},
            "Strip leading and trailing spaces from each line",
            "sed 's/^ *//;s/ *$//' raw",
            text,
        ),
        "crlf": (
            {"raw": text.replace("\n", "\r\n")},
            "Convert DOS line endings to Unix",
            r"tr -d '\r' < raw",
            text,
        ),
        "comments": (
            {"conf": "# settings\n\n" + text + "  # end\n"},
            "Discard blank and comment lines including indented comments",
            "grep -Ev '^[[:space:]]*(#|$)' conf",
            text,
        ),
        "swap": (
            {"table": table},
            "Swap the two columns, separated by one space",
            "awk '{print $2,$1}' table",
            lines(f"{v} {w}" for w, v in pairs),
        ),
        "group": (
            {"table": table},
            "Sum column two by word, output 'word sum' sorted by word",
            "awk '{s[$1]+=$2} END{for(w in s)print w,s[w]}' table | sort",
            lines(f"{w} {sum(v for k, v in pairs if k == w)}" for w in sorted({k for k, _ in pairs})),
        ),
        "rank": (
            {"table": table},
            "Sort rows numerically by column two ascending, ties by first column",
            "sort -k2,2n -k1,1 table",
            lines(f"{w} {v}" for w, v in sorted(pairs, key=lambda p: p[::-1])),
        ),
        "intersection": (
            sets,
            "List lines common to a and b sorted",
            "comm -12 a b",
            lines(sorted(set(a) & set(b))),
        ),
        "difference": (
            sets,
            "List lines in a but absent from b sorted",
            "comm -23 a b",
            lines(sorted(set(a) - set(b))),
        ),
        "merge": (
            sets,
            "Merge a and b in sorted order retaining duplicates",
            "sort -m a b",
            lines(sorted(a + b)),
        ),
        "paste": (
            {"left": lines(words[:24]), "right": numbers},
            "Pair corresponding lines of left and right with a colon",
            "paste -d: left right",
            table.replace(" ", ":"),
        ),
        "join": (
            {"a": lines(f"{w} {i}" for i, w in enumerate(a)), "b": lines(f"{w} {counts[w]}" for w in b)},
            "Inner join a and b on word, sorted as 'word valueA valueB'",
            "join a b",
            lines(f"{w} {i} {counts[w]}" for i, w in enumerate(a) if w in b),
        ),
        "paths": (
            {f"src/{w}/part {n}.txt": w for w in a} | {"src/ignore.md": text},
            "List all regular .txt paths below src recursively, starting with src/, sorted",
            "find src -type f -name '*.txt' | sort",
            lines(f"src/{w}/part {n}.txt" for w in a),
        ),
        "json": (
            {"data.json": json.dumps([{"name": w, "value": v} for w, v in pairs])},
            "Extract each name from the JSON array in order, one per line",
            """python3 -c 'import json; [print(r["name"]) for r in json.load(open("data.json"))]'""",
            lines(w for w, _ in pairs),
        ),
        "unseen-report": (
            {"events": table},
            f"Among rows with value above {n}, count each word. Print only present words as 'count word', most frequent first, ties alphabetical",
            f"""awk '$2>{n}{{print $1}}' events | sort | uniq -c | awk '{{print $1,$2}}' | sort -k1,1nr -k2,2""",
            lines(
                f"{v} {w}"
                for w, v in sorted(
                    Counter(w for w, x in pairs if x > n).items(), key=lambda p: (-p[1], p[0])
                )
            ),
        ),
        "unseen-tree": (
            {f"archive/{w}/part {n}.log": f"OK {w}\nFAIL {w}\nFAIL {w}\n" for w in a}
            | {"archive/skip.txt": "FAIL bad\n"},
            "Search nested .log files for FAIL rows. Output each distinct second field once, sorted",
            """find archive -name '*.log' -exec awk '$1=="FAIL"{print $2}' {} + | sort -u""",
            lines(a),
        ),
        "unseen-clean": (
            {"incoming": spaced.upper().replace("\n", "\r\n") + " # skip\r\n"},
            "Normalize incoming DOS lines by trimming whitespace and lowercasing. Drop comments and duplicates, keeping first occurrence order",
            r"""tr -d '\r' < incoming | awk '{$1=$1;w=tolower($0);if(w!~/^#/ && !seen[w]++) print w}'""",
            lines(dict.fromkeys(words)),
        ),
    }


# Each entry pairs the reference edit with an independent output oracle.
PROGRAMS = {
    "median": ("lower median", "sorted(xs)[(len(xs)-1)//2]", lambda a: sorted(a)[(len(a) - 1) // 2]),
    "span": ("maximum minus minimum", "max(xs)-min(xs)", lambda a: max(a) - min(a)),
    "product": ("product", "__import__('math').prod(xs)", math.prod),
    "distinct": ("number of distinct integers", "len(set(xs))", lambda a: len(Counter(a))),
    "odd": ("number of odd values", "sum(x%2 for x in xs)", lambda a: len([x for x in a if x % 2])),
    "absolute": ("sum of absolute values", "sum(map(abs,xs))", lambda a: sum(abs(x) for x in a)),
    "squares": ("sum of squares", "sum(x*x for x in xs)", lambda a: sum(x**2 for x in a)),
    "gcd": (
        "nonnegative greatest common divisor",
        "__import__('math').gcd(*xs)",
        lambda a: math.gcd(*a),
    ),
    "first-max": (
        "zero-based index of the first maximum",
        "xs.index(max(xs))",
        lambda a: max(range(len(a)), key=a.__getitem__),
    ),
    "increases": (
        "number of adjacent strictly increasing pairs",
        "sum(a<b for a,b in zip(xs,xs[1:]))",
        lambda a: sum(a[i] > a[i - 1] for i in range(1, len(a))),
    ),
    "runs": (
        "number of consecutive runs of equal values",
        "1+sum(a!=b for a,b in zip(xs,xs[1:]))",
        lambda a: 1 + sum(a[i] != a[i - 1] for i in range(1, len(a))),
    ),
    "even-sum": (
        "sum of even values",
        "sum(x for x in xs if x%2==0)",
        lambda a: sum(x for x in a if not x % 2),
    ),
    "duplicates": (
        "number of elements beyond their first occurrences",
        "len(xs)-len(set(xs))",
        lambda a: sum(n - 1 for n in Counter(a).values()),
    ),
    "weighted": (
        "sum of each value times its one-based position",
        "sum(i*x for i,x in enumerate(xs,1))",
        lambda a: sum((i + 1) * x for i, x in enumerate(a)),
    ),
    "alternating": (
        "alternating sum starting positive",
        "sum(xs[::2])-sum(xs[1::2])",
        lambda a: sum((-1) ** i * x for i, x in enumerate(a)),
    ),
    "mode": (
        "most frequent value, smallest on ties",
        "min(xs,key=lambda x:(-xs.count(x),x))",
        lambda a: min(Counter(a).items(), key=lambda p: (-p[1], p[0]))[0],
    ),
    "palindrome": (
        "1 for a palindromic sequence, otherwise 0",
        "int(xs==xs[::-1])",
        lambda a: int(a == list(reversed(a))),
    ),
    "closest": (
        "value closest to zero, smaller on ties",
        "min(xs,key=lambda x:(abs(x),x))",
        lambda a: min(a, key=lambda x: (abs(x), x)),
    ),
    "unseen-peak": (
        "largest nonempty prefix sum",
        "max(__import__('itertools').accumulate(xs))",
        lambda a: max(accumulate(a)),
    ),
    "unseen-gap": (
        "largest absolute difference between neighbors, or 0 for a singleton",
        "max((abs(x-y) for x,y in zip(xs,xs[1:])),default=0)",
        lambda a: max([0] + [abs(a[i] - a[i - 1]) for i in range(1, len(a))]),
    ),
}

# Both the CLI and the imported function must work independently.
PROJECTS = {
    "positive-total": (
        "sum of strictly positive values",
        "sum(x for x in xs if x>0)",
        lambda a: sum(max(0, x) for x in a),
    ),
    "negative-count": (
        "count of negative values",
        "sum(x<0 for x in xs)",
        lambda a: len([x for x in a if x < 0]),
    ),
    "last-max": (
        "last zero-based index of the maximum",
        "len(xs)-1-xs[::-1].index(max(xs))",
        lambda a: max(i for i, x in enumerate(a) if x == max(a)),
    ),
    "descending": (
        "1 if non-increasing, else 0",
        "int(xs==sorted(xs,reverse=True))",
        lambda a: int(all(a[i - 1] >= a[i] for i in range(1, len(a)))),
    ),
    "zero-count": ("count of zeros", "xs.count(0)", lambda a: sum(x == 0 for x in a)),
    "largest-abs": (
        "largest absolute value",
        "max(map(abs,xs))",
        lambda a: max(abs(min(a)), abs(max(a))),
    ),
    "unseen-travel": (
        "sum of absolute changes between adjacent values",
        "sum(abs(x-y) for x,y in zip(xs,xs[1:]))",
        lambda a: sum(abs(a[i] - a[i - 1]) for i in range(1, len(a))),
    ),
    "unseen-single": (
        "number of values occurring exactly once",
        "sum(xs.count(x)==1 for x in set(xs))",
        lambda a: sum(v == 1 for v in Counter(a).values()),
    ),
}

ALL = (*shell_tasks(random.Random(0)), *PROGRAMS, *PROJECTS, *workflows.TRAIN, *workflows.BLIND)
HELD_OUT = tuple(k for k in ALL if k.startswith("unseen-"))
TRAIN = tuple(k for k in ALL if k not in HELD_OUT + workflows.BLIND)


def task(kind, seed):
    if kind in workflows.TRAIN + workflows.BLIND:
        return workflows.task(kind, seed)
    rng = random.Random(seed)
    tests = []
    if kind not in PROGRAMS and kind not in PROJECTS:
        files, instruction, cmd, answer = shell_tasks(rng)[kind]
        out = f"result{rng.randrange(100)}.txt"
        prompt = f"{instruction}. Inputs: {', '.join(files)}. Write one result per line to {out} with final LF. Preserve inputs."
        return prompt, files, {out: (answer, None)}, ["ls -R", f"{cmd} > {out}"], tests

    project = kind in PROJECTS
    desc, expr, oracle = (PROJECTS if project else PROGRAMS)[kind]
    prompt = f"Repair main.py to print the {desc} for one or more integer command-line arguments. Print just the integer and newline."
    if project:
        prompt += " Also repair stats.py so compute(xs) returns that integer independently. Both files are tested."
        bug = "0" if kind in HELD_OUT else rng.choice(["0", "-1", "len(xs) + 99"])
        files = {
            "stats.py": f"def compute(xs):\n    return {bug}\n",
            "main.py": "import sys\nfrom stats import compute\nprint(compute(sys.argv[1:]))\n",
        }
        edit = f"sed -i {shlex.quote('s/return .*/return ' + expr + '/')} stats.py && sed -i '3cprint(compute(list(map(int,sys.argv[1:]))))' main.py"
    else:
        var = "xs" if kind in HELD_OUT else rng.choice(["xs", "nums", "values"])
        expr = expr.replace("xs", var)
        files = {"main.py": f"import sys\n{var} = list(map(int, sys.argv[1:]))\nprint('TODO')\n"}
        edit = "sed -i " + shlex.quote("3cprint(" + expr + ")") + " main.py"
    cases = [
        [0],
        [-4, -4],
        [-2, 0, 2],
        [3, 1, 3],
        [5, 2, 0, -1],
        [2, 2, 0, 2, -3, -3],
        [rng.randint(-9, 9) for _ in range(9)],
    ]
    for xs in cases:
        args = " ".join(map(str, xs))
        expected = str(oracle(xs))
        tests.append(("python3 -B main.py " + args, expected))
        if project:
            code = f"from stats import compute; print(compute({xs!r}))"
            tests.append(("python3 -B -c " + shlex.quote(code), expected))
    if kind not in HELD_OUT:
        entry = rng.choice(["main.py", "solve.py", "cli.py", f"tool_{rng.randrange(10000)}.py"])
        example = [rng.randint(-20, 20) for _ in range(rng.randint(3, 6))]
        prompt += f" Example: arguments {' '.join(map(str, example))} should print {oracle(example)}."
        prompt = prompt.replace("main.py", entry)
        files[entry] = files.pop("main.py")
        edit = edit.replace("main.py", entry)
        tests = [(cmd.replace("main.py", entry), y) for cmd, y in tests]
    return prompt, files, {}, ["cat *.py", edit], tests
