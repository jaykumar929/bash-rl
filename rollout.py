import re
from contextlib import ExitStack
from dataclasses import dataclass, field

import torch

from env import ShellEnv, demonstration
from examples import hints

SYSTEM = (
    "Solve the Linux task by running one Bash command per reply. "
    "Output only the command, without explanation or Markdown. "
    "You have at most {turns} replies. Files persist, shell variables and cwd reset. "
    "You start in /work. The task ends automatically when solved."
)


@dataclass
class Trajectory:
    input_ids: list = field(default_factory=list)
    action_mask: list = field(default_factory=list)
    old_logp: list = field(default_factory=list)
    reward: float = 0.0
    turns: int = 0
    errors: int = 0

    def append(self, ids, logp=None):
        action = logp is not None
        self.input_ids.extend(ids)
        self.action_mask.extend([int(action)] * len(ids))
        self.old_logp.extend(logp if action else [0.0] * len(ids))
        assert len(self.input_ids) == len(self.action_mask) == len(self.old_logp)


def encode(tokenizer, messages):
    # Qwen ChatML headers and tool observations are context, including their delimiters.
    path = Trajectory()
    for role, text in messages:
        assert role in ("system", "user", "assistant", "attempt")
        speaker = "assistant" if role == "attempt" else role
        header = tokenizer.encode(f"<|im_start|>{speaker}\n", add_special_tokens=False)
        body = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        path.append(header)
        path.append(body, [0.0] * len(body) if role == "assistant" else None)
        path.append(tokenizer.encode("\n", add_special_tokens=False))
    assert any(path.action_mask)
    return path


def parse_command(reply):
    reply = reply.strip()
    fenced = re.fullmatch(r"```(?:bash|sh)?\n(.*?)\n```", reply, re.DOTALL)
    if fenced:
        reply = fenced[1].strip()
    if "\n" in reply or "\x00" in reply or reply.startswith("```"):
        return ""
    return reply


@torch.no_grad()
def sample(model, tokenizer, histories, max_tokens, greedy=False, temperature=1.0, greedy_rows=0):
    assert temperature > 0
    assert 0 <= greedy_rows <= len(histories)
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id
    stops = {tokenizer.eos_token_id, pad}
    width = max(map(len, histories))
    ids = torch.tensor([[pad] * (width - len(h)) + h for h in histories], device=device)
    mask = torch.tensor([[0] * (width - len(h)) + [1] * len(h) for h in histories], device=device)
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    tokens = [[] for _ in histories]
    scores = [[] for _ in histories]
    done = [False] * len(histories)
    cache = {}
    for _ in range(max_tokens):
        out = model(
            ids, attention_mask=mask, position_ids=positions, use_cache=True, logits_to_keep=1, **cache
        )
        key = "cache" if hasattr(out, "cache") else "past_key_values"
        cache = {key: getattr(out, key)}
        logits = out.logits[:, -1].float()
        logp = (logits if temperature == 1 else logits / temperature).log_softmax(-1)
        ids = logp.argmax(1, keepdim=True) if greedy else torch.multinomial(logp.exp(), 1)
        if greedy_rows and not greedy:
            ids[:greedy_rows] = logp[:greedy_rows].argmax(1, keepdim=True)
        chosen = logp.gather(1, ids)
        for i, (token, score) in enumerate(zip(ids.flatten().tolist(), chosen.flatten().tolist())):
            if not done[i]:
                tokens[i].append(token)
                scores[i].append(score)
                done[i] = token in stops
        if all(done):
            break
        positions = positions[:, -1:] + 1
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    return zip(tokens, scores, done)


def chat_ids(tok, history):
    messages = [{"role": role, "content": text.replace("<|", "< |")} for role, text in history]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(prompt, add_special_tokens=False)


def batch_reply(model, tok, histories, limit, temp, greedy_rows=0):
    ids = [chat_ids(tok, h) for h in histories]
    draws = sample(model, tok, ids, limit, temperature=temp, greedy_rows=greedy_rows)
    return [tok.decode(t, skip_special_tokens=True).strip() if stop else "" for t, _, stop in draws]


def collect(
    model,
    tokenizer,
    seed,
    group_size,
    max_turns=4,
    max_tokens=96,
    kind=None,
    verbose=False,
    greedy=False,
    demo=False,
    dense=False,
    examples=None,
):
    assert group_size >= 1 and max_tokens > 0
    model.eval()
    paths = [Trajectory() for _ in range(group_size)]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    with ExitStack() as stack:
        envs = [stack.enter_context(ShellEnv(seed, kind, max_turns)) for _ in paths]
        if dense:
            envs[0].grade()
            baseline = envs[0].progress()
        messages = [
            {"role": "system", "content": SYSTEM.format(turns=max_turns)},
            {"role": "user", "content": hints(examples, envs[0].prompt) + envs[0].prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if verbose:
            print(envs[0].prompt)
        for path in paths:
            path.append(encode(prompt))
        active = list(range(group_size))
        if demo:
            assert group_size == 1 and max_turns >= 2
            commands = demonstration(envs[0])
            if seed % 2 and not envs[0].tests and not envs[0].checks and envs[0].kind != "python":
                commands = commands[1:]
        for turn in range(max_turns):
            histories = [paths[i].input_ids for i in active]
            if demo:
                if turn >= len(commands):
                    raise RuntimeError(f"Demonstration failed for {kind}, seed {seed}")
                ids = encode(commands[turn]) + [tokenizer.eos_token_id]
                replies = [(ids, [0.0] * len(ids), True)]
            else:
                replies = sample(model, tokenizer, histories, max_tokens, greedy=greedy)
            remaining = []
            for i, (ids, scores, stopped) in zip(active, replies):
                path = paths[i]
                path.append(ids, scores)  # Includes sampled stop tokens, never re-tokenize.
                reply = tokenizer.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
                command = parse_command(reply) if stopped else ""
                if command:
                    obs, path.reward, done = envs[i].step(command)
                    if "syntax error" in obs:
                        path.errors += 1
                else:
                    path.errors += 1
                    obs, path.reward, done = envs[i].step("")
                path.turns += 1
                if dense and done:
                    path.reward = envs[i].training_reward(path.reward, baseline)
                if verbose:
                    print(f"[{i}] {reply!r} -> {path.reward} {obs[:350]!r}")
                if not done:
                    # Only the sampled prefix belongs to the policy, including on truncation.
                    end = "" if ids[-1] == tokenizer.eos_token_id else "<|im_end|>"
                    obs = obs.replace("<|", "< |")
                    feedback = (
                        f"Shell result:\n{obs}\nTask still incomplete. {envs[i].prompt}\n"
                        "Reply with just the next Bash command."
                    )
                    path.append(
                        encode(
                            end
                            + "\n<|im_start|>user\n"
                            + feedback
                            + "<|im_end|>\n<|im_start|>assistant\n"
                        )
                    )
                    remaining.append(i)
            active = remaining
            if not active:
                break
        if demo and paths[0].reward != 1:
            raise RuntimeError(f"Unverified demonstration for {kind}, seed {seed}")
    return paths
