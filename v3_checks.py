from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from v3_agent import focus, mend, replace_line, suite
from v3_cases import TEST, project
from v3_rules import checks_and_edits, verify_filters
from workspace import snapshot, workspace


def refused(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Unsafe edit accepted")


def main():
    files, _ = project(TEST["options"])
    with workspace(files) as root:
        state = suite(root)
        name = next(t for t in state["failed"] if "long_flags" in t)
        _, sources = focus(root, state, name)
        checks, _ = checks_and_edits(root, state["failed"][name], sources)
        assert len(checks) == 2
        (root / "reader.py").write_text(
            "def long_flags(s):\n    return [x for x in s[1:] if x.startswith('--')]\n"
        )
        refused(lambda: verify_filters(root, checks))
        (root / "reader.py").write_text(project(TEST["options"], True)[0]["reader.py"])
        verify_filters(root, checks)
        print("Rejected a positional shortcut and accepted the correct pointwise filter.")
    demo = Path("demos/v3")
    files = {str(p.relative_to(demo)): p.read_text() for p in demo.rglob("*.py")}
    first = "validation.py:3 | if value < 0:\n    raise ValueError()\nreturn value"
    second = "ordering.py:3 | return sorted(items, key=int)"
    with workspace(files) as root:
        baseline = snapshot(root)
        state = suite(root)
        assert len(state["active"]) == 4 and len(state["failed"]) == 2
        _, targets = focus(root, state, min(state["failed"]))
        assert list(targets) == ["validation.py"]
        for action in (
            "tests/test_jobs.py:1 | pass",
            "../validation.py:3 | pass",
            "ordering.py:3 | pass",
            "validation.py:1 | pass",
            "validation.py:3 | if",
            "validation.py:3 | return value",
        ):
            refused(lambda: replace_line(targets, action))

        def exercise(draws, answer, guard=""):
            with (
                patch("v3_agent.batch_reply", side_effect=draws),
                patch("builtins.input", side_effect=answer),
                redirect_stdout(StringIO()) as text,
            ):
                mend(None, None, root, len(draws), 1, guard)
            return text.getvalue()

        def unexpected(_):
            raise AssertionError("No review expected")

        for invalid in ["raise ValueError()", "raise __import__('unittest').SkipTest()"]:
            log = exercise([["validation.py:3 | " + invalid]], unexpected)
            assert "discarded" in log and snapshot(root) == baseline
        print("Traced only called code, blocked test edits, new failures and skipped tests.")

        assert "discarded" in exercise([[first]], unexpected)
        assert "discarded" in exercise([[first], [second]], unexpected, "false")
        assert snapshot(root) == baseline
        assert "Discarded" in exercise([[first], [second]], lambda _: "n")
        assert snapshot(root) == baseline

        def stale(_):
            (root / "jobs.py").write_text("# changed by user\n")
            return "y"

        refused(lambda: exercise([[first], [second]], stale))
        assert (root / "jobs.py").read_text() == "# changed by user\n"
        (root / "jobs.py").write_text(files["jobs.py"])
        assert snapshot(root) == baseline
        print("Passed partial rollback, failed extra check, declined diff and stale workspace.")

        log = exercise([[first], [second]], lambda _: "yes", 'test "$(python3 jobs.py 9 2 2)" = "2 2 9"')
        assert "Saved" in log and not suite(root)["failed"]
        assert (root / "tests/test_jobs.py").read_text() == files["tests/test_jobs.py"]
        print("Saved a multi-line fix and a second-file edit after both checks.")
    with workspace({"main.py": "print(1)\n"}) as root:
        refused(lambda: suite(root))
    print("Rejected an empty suite.")


if __name__ == "__main__":
    main()
