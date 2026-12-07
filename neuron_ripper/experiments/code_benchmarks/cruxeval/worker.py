"""Score one greedy completion per CRUXEval-O task inside the Linux container."""

# Postprocessing and the single-generation scoring rule are adapted from CRUXEval.
# Copyright (c) 2023 Meta. See cruxeval_LICENSE.txt.
import json
import sys


def main() -> None:
    # The host launcher mounts the checksum-verified upstream executor here.
    from cruxeval_upstream_execute import check_correctness

    for line in sys.stdin:
        doc = json.loads(line)
        prediction = doc["completion"].partition("[/ANSWER]")[0]
        if "==" in prediction:
            prediction = prediction.split("==")[1]
        prediction = prediction.strip()

        passed = False
        if f"f({doc['input']})" not in prediction:
            program = f"{doc['code']}\nassert {doc['output']} == {prediction}"
            passed = check_correctness(program, timeout=3)
        print(json.dumps({"task_id": doc["id"], "passed": passed}), flush=True)


if __name__ == "__main__":
    main()
