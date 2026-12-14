import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from env import KINDS
from grpo import pack, score
from lora import inject_lora, print_params
from rollout import encode
from train import CODER, save


def batches(paths, budget):
    batch = []
    for p in sorted(paths, key=lambda x: len(x.input_ids)):
        if batch and (len(batch) + 1) * len(p.input_ids) > budget:
            yield batch
            batch = []
        batch.append(p)
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--tokens", type=int, default=640)
    p.add_argument(
        "--replay", type=Path, help="One Bash and one programming example per batch of twelve"
    )
    args = p.parse_args()
    assert min(args.batch, args.tokens) > 0
    data = args.data.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.splitlines()]
    kinds = {
        "v3": {"traced-repair"},
        "probe": {"shell-search"},
    }
    assert rows and all(
        0 <= r["seed"] < 2**31 and r["kind"] in kinds.get(r["mode"], KINDS) for r in rows
    )
    random.Random(args.seed).shuffle(rows)
    if args.replay:
        if args.batch != 12:
            p.error("--replay requires --batch 12")
        replay_data = args.replay.read_bytes()
        digest = hashlib.sha256(data + b"\x00" + replay_data).hexdigest()
        replay = [json.loads(line) for line in replay_data.splitlines()]
        pools = [[r for r in replay if r["mode"] == mode] for mode in ("shell", "program")]
        if not all(pools):
            p.error("--replay needs both shell and program examples")
        rng = random.Random(args.seed + 1)
        ordered = []
        for i in range(0, len(rows), 10):
            block = rows[i : i + 10]
            block += rng.choices(rows, k=10 - len(block))
            block += [rng.choice(pool) for pool in pools]
            rng.shuffle(block)
            ordered.extend(block)
        rows = ordered
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    state_path = args.out / "state.pt"
    has_state = args.resume and state_path.is_file()
    source = state_path if has_state else args.adapter
    saved = torch.load(source, map_location="cpu", weights_only=True) if source else {}
    args.model = saved.get("model", CODER)
    args.rank = saved.get("rank", 8)
    args.alpha = saved.get("alpha", 16.0)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    inject_lora(model, r=args.rank, alpha=args.alpha)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if saved:
        assert saved["weights"].keys() == params.keys()
        model.load_state_dict(saved["weights"], strict=False)
    print_params(model)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.0)
    signature = (digest, args.seed, args.batch, args.lr)
    start = 0
    if has_state:
        assert saved["signature"] == signature
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["seen"]
    elif args.resume:
        cfg = json.loads((args.out / "config.json").read_text())
        if (cfg["sha256"], cfg["seed"], cfg["batch"], cfg["lr"]) != signature or str(
            args.adapter
        ) != str(cfg["adapter"]):
            raise ValueError(
                "The partial run used a different dataset, starting adapter, or optimizer configuration."
            )
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "config.json").write_text(
            json.dumps(dict(vars(args), sha256=digest, examples=len(rows)), default=str, indent=2)
        )
    steps = math.ceil(len(rows) / args.batch)
    print(f"{len(rows)} examples, {steps} updates, starting at example {start}", flush=True)
    for i in range(start, len(rows), args.batch):
        step = i // args.batch + 1
        paths = [encode(tokenizer, r["messages"]) for r in rows[i : i + args.batch]]
        count = sum(sum(t.action_mask) for t in paths)
        lr = args.lr * min(1.0, step / 10) * (0.55 + 0.45 * math.cos(math.pi * i / len(rows)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for part in batches(paths, args.tokens):
            logp, _ = score(model, pack(part, tokenizer.pad_token_id, device))
            value = -logp.sum() / count
            value.backward()
            loss += value.item()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen = i + len(paths)
        line = json.dumps(
            {
                "step": step,
                "seen": seen,
                **({"bash_replay": 1, "program_replay": 1} if args.replay else {}),
                "loss": loss,
                "lr": lr,
                "grad_norm": norm.item(),
                "action_tokens": count,
            }
        )
        with (args.out / "fit.jsonl").open("a") as f:
            print(line, file=f)
        if step == 1 or step % 10 == 0 or step == steps:
            print(line, flush=True)
            save(args.out, args, params)
            state = torch.load(args.out / "adapter.pt", map_location="cpu", weights_only=True)
            state.update(signature=signature, seen=seen, optimizer=optimizer.state_dict())
            torch.save(state, args.out / "state.tmp")
            (args.out / "state.tmp").replace(state_path)


if __name__ == "__main__":
    main()
