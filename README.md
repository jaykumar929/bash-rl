# bash-rl

How much can a 1.5B model do if it can run a command, read the output and try again?

I built two tools around Qwen2.5-Coder-1.5B-Instruct. One explores a directory with Bash and answers questions using stdout. The other traces failing Python tests, proposes edits and shows a diff for review. Each uses a separate rank-8 LoRA adapter.

## A patch that fooled the tests

One exercise asked the model to keep long options and drop the bare `--` separator. The visible example started with `--`. The model proposed this line.

```python
return [opt for opt in s[1:] if opt.startswith('--')]
```

It passed. On `["--verbose", "--"]` it drops the real option and keeps the separator.

That failure led to a small change in [the verifier](v3_rules.py). When a test appears to describe a filter that treats each item independently, the verifier also tries reversing the input and repeating it. A correct filter should reverse or repeat its output in the same way. This is a heuristic. It would be wrong for a filter that keeps only the first match.

## Results

| Experiment | Exact | What counted |
| --- | ---: | --- |
| [Read-only shell investigation](results/shell.json) | 13/16 | Eight questions on two directory layouts, up to four turns |
| [Python repair, earlier adapter](results/test-v2.json) | 6/8 | Two bugs per project, same search loop as the next row |
| [Python repair, fine-tuned adapter](results/test-v3.json) | 7/8 | All visible tests and four additional examples per project |
| [After adding verifier rules](results/regression/test-v3.json) | 8/8 | Rerun on the same eight projects after inspecting failures |

These are small synthetic suites. The first two repair runs isolate the adapter change. The last row is a regression check. All 16 accepted edits in that run came from the model. The shell agent missed both versions of the duplicate-lines question and summed the wrong column in one layout.

## Run it

Use Linux or WSL2 with user namespaces enabled. The sandbox needs Bubblewrap with `--disable-userns` support. The model runs on CUDA when available. The checks below exercise the controller without downloading weights.

```bash
sudo apt-get install bubblewrap python3-venv git make
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python env.py
python grpo.py
python probe_checks.py
python v3_checks.py
```

Download the two [trained adapters](https://github.com/jaykumar929/bash-rl/releases/tag/v3.0). The first model run also downloads the base weights from Hugging Face.

```bash
mkdir -p runs
release=https://github.com/jaykumar929/bash-rl/releases/download/v3.0
curl -fL "$release/probe.pt" -o runs/probe.pt
curl -fL "$release/v3.pt" -o runs/v3.pt

mkdir -p runs/sample/logs
printf 'pear\napple\npear\nkiwi\n' > runs/sample/logs/users.logx
python play.py runs/sample --adapter runs/probe.pt \
  --ask 'How many different lines occur in the .logx file?' --check 'grep -qx 3'
```

The directory is mounted read-only. The optional check gets the proposed answer on stdin. A failed check goes back to the model as feedback.

For the repair demo, copy the broken project so you can run it again. It accepts negative IDs and sorts numbers as strings.

```bash
cp -r demos/v3 runs/jobs
python play.py runs/jobs --adapter runs/v3.pt --mend
# Review the diff and type y to save both changes.
python3 runs/jobs/jobs.py 20 2 0 2    # 0 2 2 20
```

[The repair loop](v3_agent.py) offers up to four candidates per turn for four turns. Each edit must touch a line executed by the failing test, fix that test and preserve every passing test. Before showing the diff, the agent reruns the suite in a fresh process with a different hash seed and runs ordinary unittest discovery.

Use small, trusted projects with at least two active unittests. The sandbox has no network, a two-second timeout and a 256 MiB address-space cap per process. It sees the system Python installation under `/usr`. A project that needs third-party dependencies in a virtual environment may fail to import. Review the diff before saving or running generated code on the host.

## Training and evaluation

[LoRA](lora.py) adds 2,179,072 trainable parameters across the attention projections. [Rollouts](rollout.py) record which tokens came from the model. [GRPO](grpo.py) scores only those tokens and disables the adapters for the reference pass. Groups with identical rewards provide no preference signal, so [the trainer](train.py) resamples up to a fixed budget and logs skipped updates.

```bash
# Short shell training run on one task family
python train.py --kind logs --warmup 2 --steps 3 --tasks 1 --group-size 4

# Score the published adapters
python probe_eval.py --adapter runs/probe.pt --mode audit
python v3_eval.py test --model-only --adapter runs/v3.pt --out runs/first
python v3_eval.py test --adapter runs/v3.pt --out runs/recheck
```

For the full 94-family training mix, run [sources.py](sources.py) first. It downloads two pinned source distributions and verifies their SHA-256 hashes. [probe_course.py](probe_course.py) builds the separate shell investigation lessons.

The final repair adapter used supervised fine-tuning from the earlier checkpoint. Each batch contained ten repair examples, one Bash example and one programming example. That made 200 verified repairs and 40 replay draws over 20 updates. The following run generates fresh replay data, so the resulting weights will differ from the published checkpoint.

```bash
curl -fL "$release/v2.pt" -o runs/v2.pt
python sources.py
python corpus.py runs/replay.jsonl --count 256
python v3_train.py
python fit.py runs/v3/train.jsonl --adapter runs/v2.pt --out runs/replica \
  --batch 12 --replay runs/replay.jsonl --lr 0.00012
```

The [benchmark generator](v3_cases.py) keeps the additional scoring inputs out of the model's context. [Evaluation](v3_eval.py) runs them only after search has finished. Use a new output directory for each run.
