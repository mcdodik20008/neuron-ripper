"""Check published MBPP references and assertions inside a networkless Linux container."""

import contextlib
import json
import os
import random
import subprocess
import sys
import tempfile


def check_reference(row):
    random.seed(0)
    namespace = {"__name__": "__main__"}
    tests = [*row["test_list"], *row["challenge_test_list"]]
    if not tests:
        return "missing_tests"
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        stage = "reference"
        try:
            exec(compile(row["code"], "<reference>", "exec"), namespace)
            stage = "setup"
            exec(compile(row["test_setup_code"], "<setup>", "exec"), namespace)
            for idx, test in enumerate(tests):
                stage = f"assertion_{idx + 1}"
                exec(compile(test, "<assertion>", "exec"), namespace)
        except BaseException as exc:
            dependency = f" ({exc.name})" if isinstance(exc, ModuleNotFoundError) else ""
            return f"{stage}: {type(exc).__name__}{dependency}"
    return "passed"


if __name__ == "__main__":
    if sys.argv[1:] == ["--case"]:
        print(json.dumps(check_reference(json.load(sys.stdin))))
    else:
        for line in sys.stdin:
            row = json.loads(line)
            with tempfile.TemporaryDirectory() as work:
                try:
                    case = subprocess.run(
                        [sys.executable, "-BPs", __file__, "--case"], input=line,
                        capture_output=True, encoding="utf-8", cwd=work, timeout=8,
                        env={**os.environ, "PYTHONHASHSEED": "0"},
                    )
                    status = json.loads(case.stdout) if case.returncode == 0 else f"process exited {case.returncode}"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            print(json.dumps({"task_id": row["task_id"], "status": status}), flush=True)
