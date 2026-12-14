import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora import inject_lora
from probe import investigate
from train import CODER
from v3_agent import mend, stage_copy
from workspace import clean, snapshot


def load(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(path, map_location="cpu", weights_only=True) if path else None
    name = saved["model"] if saved else CODER
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"Loading {name} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    if saved:
        inject_lora(model, r=saved["rank"], alpha=saved["alpha"])
        keys = {k for k, p in model.named_parameters() if p.requires_grad}
        if keys != saved["weights"].keys():
            raise ValueError("Checkpoint does not match the model's LoRA layers")
        model.load_state_dict(saved["weights"], strict=False)
    return model.eval(), tokenizer


def main():
    parser = argparse.ArgumentParser(description="Inspect a directory or propose a Python repair.")
    parser.add_argument("root", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=4, help="Repair proposals per turn")
    parser.add_argument(
        "--check", default="", help="Extra sandboxed Bash check. For queries, reads the answer on stdin."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ask", metavar="QUESTION")
    mode.add_argument(
        "--mend", action="store_true", help="Review a diff before writing to the given folder"
    )
    args = parser.parse_args()
    if min(args.turns, args.candidates) < 1 or not args.root.is_dir():
        parser.error("Choose an existing directory and positive turn and candidate counts")
    model, tok = load(args.adapter)
    if args.mend:
        mend(model, tok, args.root, args.turns, args.candidates, args.check)
        return
    with TemporaryDirectory(dir="/tmp") as folder:
        root = Path(folder)
        stage_copy(root, snapshot(args.root))
        (row,) = investigate(
            model, tok, [root], [args.ask], turns=args.turns, checks=[args.check], verbose=True
        )
        if row["answer"] is None:
            raise SystemExit(row["reason"])
        print(row["reason"])
        print(clean(row["answer"]), end="" if row["answer"].endswith("\n") else "\n")


if __name__ == "__main__":
    main()
