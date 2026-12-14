from env import run
from rollout import batch_reply, parse_command

SYSTEM = """Answer the question with one read-only Bash command on a single line.
Use the named files in /work. GNU coreutils and awk are available. Print only the requested data on stdout.
Assume headerless whitespace fields unless specified. Use C locale ordering and one result per line.
Never change files. Return just the command, no Markdown or explanation."""


def commands(model, tok, tasks):
    prompts = [[("system", SYSTEM), ("user", task)] for task in tasks]
    draws = batch_reply(model, tok, prompts, 112, 1.0, greedy_rows=len(tasks))
    return [parse_command(text) for text in draws]


def evaluate(root, command):
    if not command or "\0" in command:
        return "format", "", "No complete one-line command."
    return run(root, "set -o pipefail\n" + command, report=True)
