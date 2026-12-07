import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_ripper.datasets.mbpp import prepare


def example(number, code):
    return {
        "task_id": number,
        "text": " Write a function.\n\n Return its result. ",
        "code": code,
        "test_list": ["assert private_check(17)"],
        "challenge_test_list": [],
        "test_setup_code": "secret_fixture = 17",
    }


class PrepareMBPPCalibrationTest(unittest.TestCase):
    def test_selects_diverse_multiline_solutions_independent_of_input_order(self):
        simple = "def f(x): return x\n"
        loop = "def f(x):\n    for i in x:\n        print(i)\n"
        condition = "def f(x):\n    if x:\n        return 2\n    return 3\n"
        rows = [example(i, code) for i, code in enumerate([simple, loop, loop, condition], 601)]
        selected, info = prepare.choose_examples(rows, 2)
        self.assertEqual((selected, info), prepare.choose_examples(list(reversed(rows)), 2))
        self.assertEqual(info["selected_one_line"], 0)
        self.assertEqual(info["selected_by_family"], {"conditional": 1, "loop": 1})
        self.assertEqual(sorted(row["reason"] for row in info["exclusions"]),
                         ["diversity_quota", "one_line_deprioritized"])
        with self.assertRaisesRegex(ValueError, "eligible"):
            prepare.choose_examples(rows, 5)

    def test_only_audited_pairs_reach_the_manifest_and_neither_test_nor_setup_reaches_input(self):
        code = "def solve(x):\r\n    y = x + 1\r\n    return y\r\n"
        good = example(601, code)
        excluded = example(602, code)
        audit = {"counts": {"input": 2, "eligible": 1}, "exclusions": [{"task_id": 602, "reason": "evaluation_overlap"}]}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(prepare, "TARGET_COUNT", 1),
            patch.object(prepare, "train_rows", return_value=[good, excluded]),
            patch.object(prepare, "audit_candidates", return_value=([good], audit)) as verifier,
        ):
            root = Path(directory)
            manifest = prepare.prepare(root, code_bench_dir=root, xl_dir=root, image="test", offline=True)
            verifier.assert_called_once_with([good, excluded], code_bench_dir=root, xl_dir=root, image="test")
            payload = (root / "pairs.jsonl").read_bytes()
            self.assertEqual(json.loads(payload), {
                "task_id": "Mbpp/601", "prompt": "# Write a function.\n# Return its result.\n",
                "solution": code.replace("\r\n", "\n"),
            })
            self.assertEqual(manifest["pairs_sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(manifest["selected_ids"], ["Mbpp/601"])
            self.assertEqual(manifest["audit"]["exclusions"], audit["exclusions"])
            self.assertEqual(json.loads((root / "manifest.json").read_bytes()), manifest)
