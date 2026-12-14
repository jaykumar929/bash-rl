import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import build
from env import KINDS, ShellEnv
from grpo import advantages, grpo_loss, pack, reference, score
from lora import inject_lora, print_params
from projects import FRESH
from projects import TRAIN as PROJECTS
from rollout import collect, encode
from solver import checked_agent, program_agent
from tasks import HELD_OUT, PROGRAMS
from tasks import PROJECTS as MODULES
from upstream import KINDS as UPSTREAM
from workflows import BLIND, CODE, DATA

CODER = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--tasks", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--warmup", type=int, default=0, help="Supervised steps on verified demonstrations")
    p.add_argument("--eval-per-kind", type=int, default=0, help="Evaluate only, on fixed unseen seeds")
    p.add_argument("--benchmark", type=int, default=0, help="Evaluate N seeds per held-out task family")
    p.add_argument("--audit", type=int, default=0, help="New Git, package, build, data and test tasks")
    p.add_argument(
        "--transfer", type=int, default=0, help="Evaluate new combinations excluded from training"
    )
    p.add_argument(
        "--workflows", type=int, default=0, help="Evaluate fresh seeds from the 15 new training families"
    )
    p.add_argument(
        "--checked-agent", action="store_true", help="Alternate Bash and Python with grader feedback"
    )
    p.add_argument(
        "--program-agent", action="store_true", help="Evaluate full Python actions with file previews"
    )
    p.add_argument("--report", type=Path, help="Write per-task evaluation results as JSON")
    p.add_argument("--examples", type=Path, help="Retrieve related training examples during evaluation")
    p.add_argument(
        "--attempts", type=int, default=3, help="Maximum sampled groups per requested mixed group"
    )
    p.add_argument(
        "--balanced", action="store_true", help="Rotate shell, project, coding and upstream groups"
    )
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--out", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--teach-misses",
        type=Path,
        help="Pair a verified missed task with Python replay from this training JSONL",
    )
    p.add_argument(
        "--dense",
        action="store_true",
        help="Credit measurable progress above the untouched task in GRPO",
    )
    args = p.parse_args()
    if args.transfer or args.workflows:
        if (
            min(args.transfer, args.workflows) < 0
            or (args.transfer and args.workflows)
            or args.audit
            or args.benchmark
            or args.eval_per_kind
            or args.kind
        ):
            p.error("Choose one evaluation suite and a positive count")
        args.eval_per_kind = args.transfer or args.workflows
    assert min(args.steps, args.warmup, args.eval_per_kind) >= 0
    assert args.steps or args.warmup or args.eval_per_kind or args.benchmark or args.audit
    if args.audit and (args.kind or args.eval_per_kind or args.benchmark or args.audit < 0):
        p.error("--audit uses a separate task set")
    assert args.attempts > 0 and args.benchmark >= 0
    if args.benchmark and (args.kind or args.eval_per_kind):
        p.error("--benchmark uses its own held-out tasks")
    if args.program_agent and not (args.benchmark or args.eval_per_kind or args.audit):
        p.error("--program-agent is for evaluation")
    if args.checked_agent and (
        args.program_agent or not (args.benchmark or args.eval_per_kind or args.audit)
    ):
        p.error("--checked-agent requires evaluation and its own action mode")
    if args.examples and not (args.benchmark or args.eval_per_kind or args.audit):
        p.error("--examples is for evaluation")
    assert min(args.tasks, args.micro_batch, args.epochs, args.max_turns, args.max_tokens, args.rank) > 0
    assert args.group_size >= 2 and args.beta >= 0 and 0 < args.clip < 1
    return args


def evaluate(model, tokenizer, args):
    kinds = HELD_OUT if args.benchmark else ([args.kind] if args.kind else KINDS)
    if args.audit:
        kinds = FRESH
    if args.transfer:
        kinds = BLIND
    if args.workflows:
        kinds = DATA + CODE
    count = args.audit or args.benchmark or args.eval_per_kind
    total = 0
    results = []
    for kind in kinds:
        solved = 0
        for i in range(count):
            # Training seeds are always below 2**31.
            seed = 2**32 + args.seed + i
            if args.program_agent or args.checked_agent:
                solve = checked_agent if args.checked_agent else program_agent
                with ShellEnv(seed, kind, args.max_turns) as env:
                    path = solve(
                        model,
                        tokenizer,
                        env.workdir,
                        env.prompt,
                        args.max_turns,
                        args.max_tokens,
                        env,
                        args.verbose,
                        examples=args.examples,
                    )
            else:
                (path,) = collect(
                    model,
                    tokenizer,
                    seed,
                    1,
                    args.max_turns,
                    args.max_tokens,
                    kind,
                    args.verbose,
                    greedy=True,
                    examples=args.examples,
                )
            solved += path.reward == 1.0
            results.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "reward": path.reward,
                    "turns": path.turns,
                    "format_errors": path.errors,
                }
            )
        total += solved
        print(f"{kind:16} {solved}/{count} solved", flush=True)
    print(f"Total {total}/{count * len(kinds)}")
    if args.report:
        with args.report.open("x") as f:
            json.dump(
                {"config": vars(args), "solved": total, "results": results}, f, default=str, indent=2
            )


def save(out, args, params):
    checkpoint = {
        "model": args.model,
        "rank": args.rank,
        "alpha": args.alpha,
        "weights": {k: p.detach().cpu() for k, p in params.items()},
    }
    torch.save(checkpoint, out / "adapter.tmp")
    (out / "adapter.tmp").replace(out / "adapter.pt")


def update(model, tokenizer, optimizer, paths, adv, args):
    batches = []
    for start in range(0, len(paths), args.micro_batch):
        part = paths[start : start + args.micro_batch]
        batch = pack(part, tokenizer.pad_token_id, args.device)
        batches.append((batch, reference(model, batch), adv[start : start + len(part)]))

    stats = torch.zeros(3, device=args.device)
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        for batch, ref, a in batches:
            _, _, rows, _, old = batch
            logp, entropy = score(model, batch, entropy=True)
            loss, kl = grpo_loss(logp, old, ref, a, rows, args.clip, args.beta)
            (loss * (len(a) / len(paths))).backward()
            stats[0] += kl.sum()
            stats[1] += entropy.sum()
            stats[2] += kl.numel()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    kl, entropy, n = stats.tolist()
    return {"kl_div": kl / n, "policy_entropy": entropy / n, "grad_norm": norm.item()}


def main():
    args = options()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    with ShellEnv(0) as env:
        obs, _, _ = env.step("printf ready")
        if "exit=0\nstdout:\nready" not in obs:
            raise RuntimeError(f"Bubblewrap failed. Run python env.py first.\n{obs}")

    gpu = torch.device(args.device).type == "cuda"
    saved = torch.load(args.adapter, map_location="cpu", weights_only=True) if args.adapter else None
    args.model = args.model or (saved["model"] if saved else CODER)
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32
    print(f"Loading {args.model} on {args.device} ({dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()  # Keep dropout off for sampling and both likelihood passes.
    inject_lora(model, r=args.rank, alpha=args.alpha)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if args.adapter:
        assert (saved["model"], saved["rank"], saved["alpha"]) == (args.model, args.rank, args.alpha)
        assert saved["weights"].keys() == params.keys()
        model.load_state_dict(saved["weights"], strict=False)
    print_params(model)
    if args.eval_per_kind or args.benchmark or args.audit:
        return evaluate(model, tokenizer, args)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.0)
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory {out.resolve()}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    curriculum = list(KINDS)
    for i in range(args.warmup):
        if i % len(curriculum) == 0:
            random.shuffle(curriculum)
        kind = args.kind or curriculum[i % len(curriculum)]
        paths = collect(
            model,
            tokenizer,
            random.randrange(2**31),
            1,
            max(2, args.max_turns),
            args.max_tokens,
            kind,
            args.verbose,
            demo=True,
        )
        batch = pack(paths, tokenizer.pad_token_id, args.device)
        optimizer.zero_grad(set_to_none=True)
        logp, _ = score(model, batch)
        loss = -logp.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"demo {i + 1}/{args.warmup} {kind} loss={loss.item():.4f}", flush=True)
        with (out / "warmup.jsonl").open("a") as f:
            print(json.dumps({"step": i + 1, "kind": kind, "loss": loss.item()}), file=f)
        if (i + 1) % 10 == 0 or i + 1 == args.warmup:
            save(out, args, params)

    kinds = [args.kind] if args.kind else list(KINDS)
    weights = dict.fromkeys(kinds, 1.0)
    pools = [kinds]
    if args.balanced and not args.kind:
        coding = set(PROGRAMS) | set(MODULES) | set(CODE) | {"python"}
        pools = [
            list(DATA),
            list(CODE),
            [
                k
                for k in kinds
                if k not in coding and k not in PROJECTS and k not in UPSTREAM and k not in DATA
            ],
            list(PROJECTS),
            [k for k in kinds if k in coding],
            list(UPSTREAM),
        ]
    replay = []
    if args.teach_misses:
        for line in args.teach_misses.read_text().splitlines():
            row = json.loads(line)
            if row["mode"] == "program":
                assert row["kind"] in KINDS and 0 <= row["seed"] < 2**31
                replay.append(row)
        assert replay
    draws = 0
    for step in range(1, args.steps + 1):
        paths, sampled, attempted = [], [], []
        groups = []
        for _ in range(args.tasks * args.attempts):
            seed = random.randrange(2**31)
            pool = pools[draws % len(pools)]
            draws += 1
            kind = random.choices(pool, weights=[weights[k] for k in pool])[0]
            group = collect(
                model,
                tokenizer,
                seed,
                args.group_size,
                args.max_turns,
                args.max_tokens,
                kind,
                args.verbose,
                dense=args.dense,
            )
            sampled.extend(group)
            attempted.append(kind)
            groups.append({"kind": kind, "seed": seed, "rewards": [p.reward for p in group]})
            mixed = len({p.reward for p in group}) > 1
            # Keep exploring every family while favoring those with reward variation.
            weights[kind] = 0.7 * weights[kind] + 0.3 * (3.0 if mixed else 0.25)
            if mixed:
                paths.extend(group)
                if len(paths) == args.tasks * args.group_size:
                    break
        stats = {"kl_div": None, "policy_entropy": None, "grad_norm": None}
        if paths:
            rewards = torch.tensor([p.reward for p in paths], device=args.device)
            adv = advantages(rewards.view(-1, args.group_size)).flatten()
            stats = update(model, tokenizer, optimizer, paths, adv, args)
        elif replay and all(p.reward < 1 for p in sampled):
            # The demonstration is off-policy. Keep it out of GRPO ratios and solve rates.
            demo = build((kind, seed))[0]
            program = random.choice(replay)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for row in (demo, program):
                path = encode(tokenizer, row["messages"])
                logp, _ = score(model, pack([path], tokenizer.pad_token_id, args.device))
                loss = -logp.mean()
                (loss / 2).backward()
                losses.append(loss.item())
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.update(supervised_losses=losses, replay_kind=program["kind"], grad_norm=norm.item())
        turns = sum(p.turns for p in sampled)
        metrics = dict(
            step=step,
            solve_rate=sum(p.reward == 1 for p in sampled) / len(sampled),
            mean_reward=sum(p.reward for p in sampled) / len(sampled),
            avg_turns=turns / len(sampled),
            mixed_groups=len(paths) // args.group_size,
            sampled_kinds=attempted,
            groups=groups,
            updated=bool(paths) or "supervised_losses" in stats,
            update_type="grpo" if paths else "supervised" if "supervised_losses" in stats else "skip",
            format_error_rate=sum(p.errors for p in sampled) / turns,
            **stats,
        )
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            print(line, file=f)
        save(out, args, params)


if __name__ == "__main__":
    main()
