import fnmatch
import random
import shlex
from collections import Counter
from pathlib import PurePosixPath

DATA = (
    "http-errors",
    "inventory",
    "stale-hosts",
    "config-values",
    "release-list",
    "slow-requests",
    "checksum-list",
    "ticket-counts",
)
CODE = ("slug", "extension", "unique-args", "duration", "initials", "key-value", "transform-args")
BLIND = (
    "transfer-status",
    "transfer-paths",
    "transfer-join",
    "transfer-limits",
    "transfer-basename",
    "transfer-range",
)
TRAIN = DATA + CODE


def lines(xs):
    return "".join(f"{x}\n" for x in xs)


def script(kind, rng):
    sep = rng.choice(["-", "_", "."])
    suffix = rng.choice(["ms", "s", "min"])
    specs = {
        "slug": (
            f"lowercase all words across arguments and join with {sep!r}, collapsing whitespace",
            f"{sep!r}.join(' '.join(args).lower().split())",
            lambda a: sep.join(w.lower() for s in a for w in s.split()),
        ),
        "extension": (
            "print the final file extension of the first path without its dot, or an empty line if absent",
            "os.path.splitext(args[0])[1][1:]",
            lambda a: PurePosixPath(a[0]).suffix[1:],
        ),
        "unique-args": (
            "print distinct arguments in first-seen order separated by spaces",
            "' '.join(dict.fromkeys(args))",
            lambda a: " ".join(x for i, x in enumerate(a) if x not in a[:i]),
        ),
        "duration": (
            f"sum integer arguments ending in {suffix!r}, ignoring all other arguments. Strip that suffix before adding. Inputs with that suffix always have an integer prefix",
            f"sum(int(x[:-{len(suffix)}]) for x in args if x.endswith({suffix!r}))",
            lambda a: sum(int(x.removesuffix(suffix)) for x in a if x.endswith(suffix)),
        ),
        "initials": (
            "print the uppercase initials of all whitespace-separated words across arguments, without separators",
            "''.join(x[0].upper() for x in ' '.join(args).split())",
            lambda a: "".join(w[0] for x in a for w in x.split()).upper(),
        ),
        "key-value": (
            "print the value after the first equals sign in the last argument starting with mode=, or default if absent",
            "next((x.split('=',1)[1] for x in reversed(args) if x.startswith('mode=')), 'default')",
            lambda a: dict(x.split("=", 1) for x in a if "=" in x).get("mode", "default"),
        ),
        "transfer-basename": (
            "print the last path component of each argument on a separate line. Paths have no trailing slash",
            r"'\n'.join(os.path.basename(x) for x in args)",
            lambda a: "\n".join(x.split("/")[-1] for x in a),
        ),
        "transfer-range": (
            "print all integers from the first argument through the second inclusive in ascending order separated by commas. The first is never larger",
            "','.join(map(str,range(int(args[0]),int(args[1])+1)))",
            lambda a: ",".join(str(i) for i in range(int(a[0]), int(a[1]) + 1)),
        ),
    }
    desc, expr, oracle = specs[kind]
    cases = [
        ["North  East", "west", "west"],
        ["a/b.tar.gz", "b/c", "a/b.tar.gz"],
        [".hidden"],
        ["folder.v1/file"],
        ["mode=on", "mode=a=b", "x=2"],
        ["mode="],
        ["one Two", "THREE"],
    ]
    if kind == "duration":
        cases = [
            [f"{rng.randrange(100)}{suffix}", "bad", f"-2{suffix}"],
            ["none"],
            [f"0{suffix}"],
            [f"5{suffix}"] * 3,
        ]
    if kind == "transfer-range":
        cases = [["0", "0"], ["-4", "2"], ["11", "15"], ["8", "8"]]
    name = rng.choice(["cli", "format", "report", "convert"]) + str(rng.randrange(1000)) + ".py"
    prefix = "import os, sys\nargs = sys.argv[1:]\n"
    cmd = "sed -i " + shlex.quote("3cprint(" + expr.replace("\\", "\\\\") + ")") + " " + name
    tests = [(shlex.join(["python3", "-B", name, *a]), str(oracle(a))) for a in cases]
    prompt = f"Fix {name}. It must {desc}. Use sys.argv[1:] and print a final newline."
    return prompt, {name: prefix + "print('unfinished')\n"}, {}, ["cat " + name, cmd], tests


def transform(rng):
    # Compose filters, transforms and reductions independently of the reference commands.
    tag = rng.choice(["a", "b", "x"])
    limit = rng.randint(2, 6)
    filters = [
        (f"starting with {tag!r}", f"x.startswith({tag!r})", lambda s: s[:1] == tag),
        (f"at least {limit} characters long", f"len(x) >= {limit}", lambda s: len(s) >= limit),
        (f"without {tag!r}", f"{tag!r} not in x", lambda s: s.find(tag) < 0),
        (
            "containing a digit",
            "any(c.isdigit() for c in x)",
            lambda s: any(c in "0123456789" for c in s),
        ),
    ]
    maps = [
        ("uppercase them", "x.upper()", str.upper),
        ("strip surrounding spaces", "x.strip()", str.strip),
        ("reverse each string", "x[::-1]", lambda s: "".join(reversed(s))),
        ("convert them to lowercase", "x.lower()", str.lower),
    ]
    orders = [
        ("keep input order", "ys", list),
        ("sort lexically", "sorted(ys)", sorted),
        (
            "remove duplicates in first occurrence order",
            "dict.fromkeys(ys)",
            lambda a: [x for i, x in enumerate(a) if x not in a[:i]],
        ),
        (
            "sort by increasing length, preserving ties",
            "sorted(ys,key=len)",
            lambda a: sorted(a, key=len),
        ),
    ]
    desc, cond, keep = rng.choice(filters)
    action, expr, convert = rng.choice(maps)
    order, result, arrange = rng.choice(orders)
    sep = rng.choice([",", "|", " ", ":"])
    name = rng.choice(["select", "filter", "format", "names"]) + ".py"
    prompt = f"Repair {name}. Keep command-line arguments {desc}, then {action}, then {order}. Print the results joined by {sep!r} and a newline, even if empty."
    source = (
        f"import sys\nys = [{expr} for x in sys.argv[1:] if {cond}]\nprint({sep!r}.join({result}))\n"
    )
    cases = [
        [],
        ["a1", "x", "a1", "B2", "a B", "b123456"],
        ["  xY  ", "b", "ax", "z12", "Xy"],
        ["abc123", "abc123", "x9", "x90", "B"],
    ]
    tests = [
        (shlex.join(["python3", "-B", name, *a]), sep.join(arrange([convert(x) for x in a if keep(x)])))
        for a in cases
    ]
    cmd = "printf %b " + shlex.quote(source.encode("unicode_escape").decode()) + " > " + name
    return prompt, {name: "import sys\nprint(sys.argv[1:])\n"}, {}, ["cat " + name, cmd], tests


def task(kind, seed):
    rng = random.Random(seed)
    if kind == "transform-args":
        return transform(rng)
    if kind in CODE or kind in BLIND[-2:]:
        return script(kind, rng)
    tag = str(rng.randrange(10000))
    src = rng.choice(["batch", "daily", "snapshot", "incoming"]) + tag
    out = rng.choice(["result", "report", "export"]) + str(rng.randrange(100)) + ".txt"
    hosts = ["web", "db", "queue", "proxy", "cache", "worker"]
    rows = [
        (rng.choice(hosts), rng.choice([200, 301, 404, 500, 503]), rng.randrange(1000))
        for _ in range(36)
    ]
    files = {src: lines(f"{h} {s} {t}" for h, s, t in rows)}
    inspect = f"head {src}"
    if kind == "http-errors":
        limit = rng.choice([400, 500])
        desc = f"{src} contains host, HTTP status and latency. List distinct hosts with any status >= {limit}, sorted alphabetically"
        cmd = f"""awk '$2 >= {limit} {{print $1}}' {src} | sort -u"""
        answer = sorted({h for h, s, t in rows if s >= limit})
    elif kind == "slow-requests":
        limit = rng.randrange(250, 700)
        desc = f"From {src} (host status milliseconds), print host and latency separated by a space for requests slower than {limit} ms, in original order"
        cmd = f"""awk '$3 > {limit} {{print $1,$3}}' {src}"""
        answer = [f"{h} {t}" for h, s, t in rows if t > limit]
    elif kind == "transfer-status":
        desc = f"From {src} (host status latency), count requests per HTTP status. Print status then count separated by one space, sorted by status"
        cmd = f"""awk '{{n[$2]++}} END {{for(s in n) print s,n[s]}}' {src} | sort"""
        answer = [f"{s} {n}" for s, n in sorted(Counter(s for h, s, t in rows).items())]
    elif kind in ("inventory", "transfer-paths", "checksum-list"):
        import hashlib

        files = {
            f"{src}/{d}/{h}.{ext}": h + tag + "\n"
            for d in ("day one", "day2/sub")
            for h, ext in zip(hosts, ["log", "txt", "log", "bak", "txt", "log"])
        }
        inspect = f"find {src} -type f"
        if kind == "checksum-list":
            desc = f"Generate a sha256sum manifest of all regular files under {src}, sorted by relative path including {src}/. Use two spaces between digest and path"
            cmd = f"find {src} -type f -print0 | sort -z | xargs -0 sha256sum"
            answer = [hashlib.sha256(files[p].encode()).hexdigest() + "  " + p for p in sorted(files)]
        else:
            ext = rng.choice(["log", "txt"])
            desc = f"Recursively list *.{ext} files under {src} in lexical order, including the {src}/ prefix"
            cmd = f"find {src} -type f -name '*.{ext}' | sort"
            answer = sorted(p for p in files if fnmatch.fnmatch(p, "*." + ext))
            if kind == "transfer-paths":
                desc += ". Remove the prefix and extension from each output line after sorting"
                cmd += f" | sed 's|^{src}/||;s/[.]{ext}$//'"
                answer = [p.split("/", 1)[1].rsplit(".", 1)[0] for p in answer]
    elif kind in ("stale-hosts", "transfer-join"):
        other = "active" + tag
        rng.shuffle(hosts)
        a, b = hosts[:4], hosts[2:]
        inspect = f"head {src} {other}"
        if kind == "stale-hosts":
            files = {src: lines(a + a), other: lines(b)}
            desc = f"List hosts in {src} absent from {other}, once each in alphabetical order"
            cmd = f"sort -u {other} > /tmp/active && sort -u {src} | comm -23 - /tmp/active"
            answer = sorted(set(a) - set(b))
        else:
            files = {
                src: lines(f"{x} {i}" for i, x in enumerate(a)),
                other: lines(f"{x} zone{i}" for i, x in enumerate(b)),
            }
            desc = f"Inner join {src} (host id) with {other} (host zone). Output host, zone, id separated by spaces in host order"
            cmd = f"sort {src} > /tmp/ids && sort {other} | join - /tmp/ids"
            answer = [f"{x} zone{b.index(x)} {a.index(x)}" for x in sorted(set(a) & set(b))]
    elif kind == "config-values":
        key = rng.choice(["url", "token_name", "path"])
        files[src] = lines(
            f"{k}={h}?n={t}" for h, s, t in rows for k in [rng.choice([key, "#" + key, "other"])]
        )
        desc = f"Extract values of lines beginning exactly {key}= in {src}. Preserve subsequent equals signs and line order"
        cmd = f"sed -n 's/^{key}=//p' {src}"
        answer = [x.partition("=")[2] for x in files[src].splitlines() if x.startswith(key + "=")]
    elif kind == "release-list":
        versions = [f"v{rng.randrange(15)}.{rng.randrange(30)}" for _ in rows]
        files[src] = lines(versions + versions[:4])
        desc = f"List distinct releases in {src} in ascending numeric major then minor version order"
        cmd = f"sort -Vu {src}"
        answer = sorted(set(versions), key=lambda v: tuple(map(int, v[1:].split("."))))
    elif kind == "ticket-counts":
        files[src] = lines(h for h, s, t in rows)
        desc = f"Count tickets per owner in {src} (one owner per line). Print count then owner separated by one space, highest counts first, ties alphabetical"
        cmd = f"""sort {src} | uniq -c | sort -k1,1nr -k2,2 | awk '{{print $1,$2}}'"""
        answer = [
            f"{n} {h}"
            for h, n in sorted(Counter(files[src].splitlines()).items(), key=lambda p: (-p[1], p[0]))
        ]
    elif kind == "transfer-limits":
        desc = f"From {src} (host status latency) list each host and its highest latency separated by a space, sorted by hostname"
        cmd = f"""awk '!($1 in m)||$3>m[$1]{{m[$1]=$3}} END{{for(h in m) print h,m[h]}}' {src} | sort"""
        answer = [f"{h} {max(t for x, s, t in rows if x == h)}" for h in sorted({x for x, s, t in rows})]
    else:
        raise ValueError(kind)
    prompt = rng.choice(
        [
            f"{desc}. Save the result in {out}.",
            f"Create {out} for operations. {desc}.",
            f"{desc}. Redirect the output to {out}.",
        ]
    )
    return (
        prompt + " Keep inputs intact. End each row with a newline.",
        files,
        {out: (lines(answer), None)},
        [inspect, cmd + " > " + out],
        [],
    )
