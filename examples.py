import json
import math
import re
from collections import Counter
from functools import lru_cache
from itertools import pairwise

from env import KINDS


def terms(text):
    words = re.findall("[a-z]{2,}", text.lower())
    return set(words) | set(pairwise(words))


@lru_cache(maxsize=4)
def index(path, mode):
    rows = []
    freq = Counter()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["mode"] != mode or row["kind"] not in KINDS or not 0 <= row["seed"] < 2**31:
                continue
            messages = row["messages"]
            task = messages[1][1].split("\nTask: ")[-1].split("\nWrite the entire")[0]
            answer = messages[-1][1]
            if messages[-1][0] != "assistant" or len(answer) > 950:
                continue
            keys = terms(task)
            freq.update(keys)
            rows.append((keys, row["kind"], task, answer))
    weights = {k: math.log((len(rows) + 1) / (n + 1)) ** 2 for k, n in freq.items()}
    return rows, weights


def hints(path, task, mode="shell"):
    if not path:
        return ""
    rows, weights = index(path, mode)
    query = terms(task)

    def mass(keys):
        return sum(weights.get(k, 0) for k in keys)

    matches = []
    size = mass(query)
    for keys, kind, prompt, answer in rows:
        shared = keys & query
        if len(shared) < 3:
            continue
        score = mass(shared) / max(1e-8, math.sqrt(size * mass(keys)))
        if score >= 0.12:
            matches.append((score, kind, prompt, answer))
    seen = set()
    examples = []
    for _, kind, prompt, answer in sorted(matches, reverse=True):
        if kind in seen:
            continue
        seen.add(kind)
        examples.append(f"Example task: {prompt[:450]}\nExample solution:\n{answer}")
        if len(seen) == 2:
            break
    if not examples:
        return ""
    return (
        "Related examples from different workspaces. Adapt paths, operations and arguments to the actual request.\n"
        + "\n\n".join(examples).replace("<|", "< |")
        + "\n\nActual request:\n"
    )
