"""Executed only inside Bubblewrap, once per fresh test run."""

import inspect
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout


class Results(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.runs = {}

    def startTest(self, test):
        super().startTest(test)
        method = getattr(test, test._testMethodName)
        file = inspect.getsourcefile(method)
        self.lines = {}
        self.runs[test.id()] = dict(
            file=os.path.relpath(file), line=method.__code__.co_firstlineno, hits=self.lines
        )
        if os.environ.get("TRACE_LINES"):
            sys.settrace(self.trace)

    def trace(self, frame, event, arg):
        file = frame.f_code.co_filename
        if not file.startswith("/work/") or not file.endswith(".py"):
            return None
        if event == "line" and len(self.lines) < 512:
            self.lines[file[6:] + ":" + str(frame.f_lineno)] = None
        return self.trace

    def stopTest(self, test):
        sys.settrace(None)
        super().stopTest(test)


def main():
    directory = "tests" if os.path.isdir("tests") else "."
    results = Results()
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        unittest.defaultTestLoader.discover(directory).run(results)
    failures = {}
    for test, error in results.errors + results.failures:
        name = getattr(test, "test_case", test).id()
        if name not in results.runs:
            raise RuntimeError(error[-600:])
        failures[name] = error[-850:]
    if results.unexpectedSuccesses or len(results.runs) != results.testsRun:
        raise RuntimeError("Duplicate test IDs or unexpected successes.")
    excluded = [t.id() for t, _ in results.skipped + results.expectedFailures]
    for key in excluded:
        results.runs.pop(key, None)
    failed = {}
    for name, error in failures.items():
        info = results.runs[name]
        failed[name] = dict(
            error=error, file=info["file"], line=info["line"], hits=list(info["hits"])[-100:]
        )
    print(
        json.dumps(
            dict(
                active=sorted(results.runs),
                failed=failed,
                tests=sorted({v["file"] for v in results.runs.values()}),
            )
        )
    )


if __name__ == "__main__":
    main()
