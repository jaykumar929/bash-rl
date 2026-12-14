import re
import shlex
from contextlib import contextmanager, nullcontext

from env import read_file, run
from examples import hints
from lora import LoRALinear, set_lora
from rollout import Trajectory, sample


@contextmanager
def base_weights(model):
    active = model is not None and any(isinstance(m, LoRALinear) and m.enabled for m in model.modules())
    if active:
        print("Using the base model for this generation.")
        set_lora(model, False)
    try:
        yield
    finally:
        if active:
            set_lora(model, True)


def generate(model, tokenizer, prompt, limit, shell=False):
    messages = [
        {
            "role": "system",
            "content": "You are a Python programmer. Return only complete executable Python 3 source. Use the standard library. No Markdown or explanation.",
        },
        {"role": "user", "content": prompt.replace("<|", "< |")},
    ]
    if shell:
        messages[0]["content"] = (
            "Return only an executable Linux Bash script. You may use multiple lines and here documents. "
            "No Markdown or explanation. Use python3 if needed."
        )
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens, _, stopped = next(sample(model, tokenizer, [ids], limit, greedy=True))
    code = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    language = "bash|sh|shell" if shell else "python|py"
    block = re.search(rf"```(?:{language})?\s*\n(.*?)```", code, re.DOTALL)
    if block:
        code = block[1]
    if not stopped or not code or "\0" in code:
        return ""
    return code.strip() + "\n"


def write_python(name, code):
    write = (
        "import sys,pathlib; p=pathlib.Path(sys.argv[1]); s=sys.argv[2]; "
        "compile(s,str(p),'exec'); p.write_text(s)"
    )
    return shlex.join(["python3", "-I", "-c", write, name, code])


def checked_agent(
    model,
    tokenizer,
    root,
    task,
    turns,
    limit,
    env=None,
    verbose=False,
    examples=None,
    check=None,
    start=0,
):
    assert (env is None) != (check is None)
    path = Trajectory()
    feedback = ""
    if check:
        feedback = run(root, check)
        if feedback.startswith("exit=0\n"):
            path.reward = 1.0
            if verbose:
                print("Check already passed before any edits.")
            return path
    target = re.match(r"(?:create|write|fix|repair|update)\s+`?([\w-]+\.py)\b(?!/)", task, re.IGNORECASE)
    for i in range(start, start + turns):
        shell = i % 2 == 0
        preview = run(
            root,
            r"""find . -path './.git' -prune -o -type f -exec sh -c 'for f; do printf "\n%s\n" "$f"; head -c 300 "$f"; done' sh {} +""",
        )
        prompt = (
            hints(examples, task, "shell" if shell else "program")
            + f"Workspace files and excerpts\n{preview[:1800]}\n{feedback}\nTask: {task}\n"
            "Perform the task in this directory now. Read the actual input files. "
            "Write the requested files to disk. Keep tests and unrelated files intact. "
            "If repairing source, write the corrected source into the named file. "
            "Return only the script that makes these changes."
        )
        if target and not shell:
            name = target[1]
            source, _ = read_file(root, name)
            prompt = (
                f"Task: {task}\nCurrent {name}\n{(source or '')[:3000]}\n{feedback[-700:]}\n"
                f"Return the complete corrected Python source for {name}. "
                "The runner saves your reply to that file. Do not write a wrapper that creates the file."
            )
        with base_weights(model) if i % 4 in (1, 2) else nullcontext():
            code = generate(model, tokenizer, prompt, limit, shell=shell)
        path.turns += 1
        if not code:
            path.errors += 1
            feedback = "Previous script was incomplete. Use a shorter solution."
            continue
        command = code if shell else shlex.join(["python3", "-c", code])
        if target and not shell:
            command = write_python(target[1], code)
        if verbose:
            print("Bash" if shell else "Python", repr(code), flush=True)
        if env is not None:
            obs, path.reward, _ = env.step(command)
        else:
            obs = run(root, command)
            result = run(root, check)
            path.reward = float(result.startswith("exit=0\n"))
            obs += "\nCheck output\n" + result
        if verbose:
            print(repr(obs[-1000:]), flush=True)
        if path.reward == 1:
            break
        feedback = f"Check failed after this script\n{code[:800]}\n{obs[-900:]}\nTry another approach."
    return path


def program_agent(
    model, tokenizer, root, task, turns, limit=384, env=None, verbose=False, examples=None
):
    # Use only visible files and the same post-action feedback as the shell policy.
    names = [
        p.name for p in root.glob("*.py") if p.name in task and read_file(root, p.name)[0] is not None
    ]
    entry = min(names, key=task.index) if names else None
    order = sorted(names, key=lambda name: name == entry)
    preview = run(
        root,
        r"""find . -type f -exec sh -c 'for f; do printf "\n%s\n" "$f"; head -c 300 "$f"; done' sh {} +""",
    )
    path = Trajectory()
    feedback = ""
    previous = ""
    if verbose:
        print(task, flush=True)
    for turn in range(turns):
        if names:
            name = order[turn % len(order)]
            files = "\n".join(f"{n}\n{read_file(root, n)[0]}" for n in names)
            role = (
                "Implement the CLI. Convert numeric arguments from sys.argv before computing. "
                "Use the project's helper function if present. Print only the requested answer."
                if name == entry
                else "Implement the imported function. Return its result. Do not run the CLI."
            )
            prompt = (
                f"Project files\n{files[:4500]}\n{feedback}\nTask: {task}\n"
                f"Write the entire corrected {name} only. {role} Handle edge cases."
            )
        else:
            prompt = (
                f"Current directory, with file previews:\n{preview[:1800]}\n{feedback}\n"
                f"Task: {task}\nWrite a Python script that performs this task now in the current "
                "directory. Read the actual files. Write requested output files, preserving input "
                "files unless edits were requested. Use newline-terminated output."
            )
        code = generate(model, tokenizer, hints(examples, task, "program") + prompt, limit)
        path.turns += 1
        if not code:
            path.errors += 1
            feedback = "Previous answer was incomplete. Use shorter code."
            continue
        if verbose:
            print(f"--- {name if names else 'Python action'} ---")
            print("".join(c for c in code if c.isprintable() or c in "\n\t"), flush=True)
        if names:
            command = write_python(name, code)
            if name == entry and "integer command-line" in task:
                command += " && " + shlex.join(["python3", "-B", "./" + entry, "3", "-2", "5", "5"])
        else:
            command = shlex.join(["python3", "-c", code])
        if env is not None:
            obs, path.reward, done = env.step(command)
        else:
            obs = run(root, command)
            done = obs.startswith("exit=0\n") and (not names or name == entry)
        if verbose:
            print(repr(obs[:600]), flush=True)
        if done:
            break
        feedback = f"Previous attempt did not finish the task.\n{code[:1000]}\n{obs[:800]}\nCorrect the mistake."
        if feedback == previous:
            break
        previous = feedback
    return path
