"""Pass one generated continuation to the upstream Python checker inside Docker."""

import json
import sys


def main() -> None:
    from humaneval_xl_execution import check_correctness

    for line in sys.stdin:
        item = json.loads(line)
        result = check_correctness(item["problem"], item["completion"], timeout=15.0, completion_id=0)
        print(json.dumps({key: result[key] for key in ("task_id", "passed", "result")}), flush=True)


if __name__ == "__main__":
    main()
