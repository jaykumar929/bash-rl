import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from env import run
from play import load
from rollout import batch_reply
from v3_agent import search
from v3_cases import tasks
from workspace import snapshot, workspace


def bench(model, tok, split, turns, count, rules):
    jobs = list(tasks(split))
    results = []
    for offset in range(0, len(jobs), 4):
        with ExitStack() as stack:
            sessions, rows, active = [], [], {}
            for name, files, hidden in jobs[offset : offset + 4]:
                root = stack.enter_context(workspace(files))
                log = []
                session = search(root, snapshot(root), turns, log=log, rules=rules)
                active[len(rows)] = None
                sessions.append((session, root, files, hidden))
                rows.append(dict(project=name, attempts=log))
            for turn in range(turns + 1):
                waiting = {}
                for k, batch in active.items():
                    session, root, files, hidden = sessions[k]
                    try:
                        waiting[k] = session.send(batch)
                    except StopIteration as done:
                        edits = done.value
                        if edits:
                            assert all(
                                (root / p).read_text() == s for p, s in files.items() if p not in edits
                            )
                            assert not any(p.startswith("tests/") for p in edits)
                        # Scoring begins only after the agent finishes.
                        exact = bool(edits) and run(root, hidden, report=True)[0] == "0"
                        rows[k].update(accepted=bool(edits), exact=exact, files=list(edits))
                        print(rows[k]["project"], "preview", bool(edits), "exact", exact, flush=True)
                    except ValueError as err:
                        rows[k].update(accepted=False, exact=False, files=[], error=str(err))
                if not waiting:
                    break
                torch.manual_seed(54100 + offset * 100 + turn)
                size = len(waiting)
                proposals = batch_reply(
                    model, tok, list(waiting.values()) * count, 128, 0.6, greedy_rows=size
                )
                active = {k: proposals[n::size] for n, k in enumerate(waiting)}
            assert all("exact" in row for row in rows)
            results.extend(rows)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="+", choices=["dev", "test"])
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/v3"))
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument(
        "--model-only", action="store_true", help="Disable inferred filter checks and fallback edits"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model, tok = load(args.adapter)
    for split in args.split:
        dest = args.out / f"{split}.json"
        assert not dest.exists(), dest
        rows = bench(model, tok, split, args.turns, args.candidates, not args.model_only)
        summary = dict(
            total=len(rows),
            exact=sum(r["exact"] for r in rows),
            wrong=sum(r["accepted"] and not r["exact"] for r in rows),
            declined=sum(not r["accepted"] for r in rows),
        )
        print(summary, flush=True)
        with dest.open("x") as f:
            json.dump(
                dict(
                    split=split,
                    adapter=str(args.adapter),
                    sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(),
                    turns=args.turns,
                    candidates=args.candidates,
                    rules=not args.model_only,
                    summary=summary,
                    rows=rows,
                ),
                f,
                indent=2,
            )
