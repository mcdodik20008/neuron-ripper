"""Runs inside the read-only, network-isolated EvalPlus container."""

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    dataset, mode = sys.argv[1:]
    if dataset not in {"humaneval", "mbpp"} or mode not in {"score", "smoke", "gold", "gold_raw"}:
        raise ValueError(f"Unknown dataset or mode: {dataset}, {mode}")
    archive = Path("/inputs/problems.jsonl.gz")
    raw = gzip.decompress(archive.read_bytes())
    problems = [json.loads(line) for line in raw.splitlines()]
    if mode == "smoke":
        problems = problems[:2]
        raw = b"".join((json.dumps(p) + "\n").encode() for p in problems)
    test_data = Path("/tmp/problems.jsonl")
    test_data.write_bytes(raw)
    os.environ[f"{dataset.upper()}_OVERRIDE_PATH"] = str(test_data)
    if dataset == "mbpp":
        os.environ["EVALPLUS_MAX_MEMORY_BYTES"] = str(8 * 1024**3)

    import evalplus
    from evalplus.evaluate import evaluate
    from evalplus.sanitize import sanitize
    if Path(evalplus.__file__) != Path("/opt/evalplus/evalplus/__init__.py"):
        raise RuntimeError("The scorer imported EvalPlus from outside the pinned source tree")

    if mode == "smoke":
        first, second = problems
        samples = [
            {"task_id": first["task_id"], "solution": first["prompt"] + first["canonical_solution"]},
            {"task_id": second["task_id"], "solution": "raise AssertionError()"},
        ]
    elif mode in {"gold", "gold_raw"}:
        samples = [{"task_id": p["task_id"], "solution": p["prompt"] + p["canonical_solution"]}
                   for p in problems]
    else:
        samples = [json.loads(line) for line in Path("/inputs/generations.jsonl").read_text().splitlines()]
    lookup = {row["task_id"]: row for row in samples}
    ids = [row["task_id"] for row in problems]
    if len(lookup) != len(samples) or len(samples) != len(ids) or set(lookup) != set(ids):
        raise ValueError("Expected exactly one complete solution for every task ID")

    sanitized = Path("/tmp/samples.jsonl")
    with sanitized.open("w") as out:
        for problem in problems:
            task_id = problem["task_id"]
            solution = lookup[task_id]["solution"]
            if mode == "score":
                prompt = problem["prompt"].strip() + "\n"
                if not solution.startswith(prompt):
                    raise ValueError(f"Solution lacks the official base-model prompt for {task_id}")
                solution = prompt + solution[len(prompt):].replace("\t", "    ")
            clean = solution if mode == "gold_raw" else sanitize(solution, entrypoint=problem["entry_point"])
            out.write(json.dumps({"task_id": task_id, "solution": clean}) + "\n")
    evaluate(dataset=dataset, samples=str(sanitized), parallel=2)
    result_files = list(Path("/tmp").glob("samples*eval_results.json"))
    if len(result_files) != 1:
        raise RuntimeError(f"Expected exactly one official EvalPlus output, found {result_files}")
    official = json.loads(result_files[0].read_text())
    if official["hash"] != hashlib.md5(raw).hexdigest() or set(official["eval"]) != set(ids):
        raise RuntimeError("Official results do not cover the supplied dataset")
    scores = []
    for task_id in ids:
        (row,) = official["eval"][task_id]
        passed = row["base_status"] == row["plus_status"] == "pass"
        scores.append({"task_id": task_id, "passed": passed,
                       "base_status": row["base_status"], "plus_status": row["plus_status"]})
    if mode == "smoke" and [row["passed"] for row in scores] != [True, False]:
        raise RuntimeError("The official scorer did not distinguish positive and negative controls")
    report = {"scores": scores, "evalplus_commit": os.environ["EVALPLUS_OFFICIAL_COMMIT"],
              "max_memory_bytes": int(os.environ.get("EVALPLUS_MAX_MEMORY_BYTES", 4 * 1024**3)),
              "dataset_md5": official["hash"]}
    if mode in {"gold", "gold_raw"}:
        report["reference_failures"] = {
            row["task_id"]: {
                k: official["eval"][row["task_id"]][0][k]
                for k in ("base_fail_tests", "plus_fail_tests")
            } for row in scores if not row["passed"]
        }
    print("EVALPLUS_REPORT=" + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
