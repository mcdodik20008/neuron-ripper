import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks import (
    BASELINE_1_5B, BASE_1_5B_MODEL, BASE_1_5B_REVISION, BASE_1_5B_SHA256, DEFAULT_VARIANTS,
    evalplus as score_evalplus, report as compare, runner,
)


def json_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row) + "\n" for row in records).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


class CodeBenchSizeComparisonTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.task = "humaneval_plus"
        self.suffix = "_1_5b_vs_joint_humaneval_plus"
        self.enterContext(patch.object(compare, "BOOTSTRAP_REPLICATES", 100))

    def add_fixture(self, variants=compare.SIZE_COMPARISON):
        json_file(self.root / "data/evalplus_metadata.json", {self.task: {"url": "fixture", "version": "fixture"}})
        digest = rows(self.root / f"data/{self.task}.jsonl", [{"task_id": k} for k in range(4)])
        for variant in variants:
            path = self.root / "generations" / self.task / f"{variant}.jsonl"
            generation_sha = rows(path, [{"task_id": k, "stop_reason": "eos"} for k in range(4)])
            marker = dict(task=self.task, rows=4, dataset_sha256=digest, gpu="fixture", dtype="bf16",
                          torch="fixture", transformers="fixture", generation="greedy", max_new_tokens=8,
                          stop_strings=["stop"], parameters=100, vocab_size=10, intermediate_size=5)
            if variant == BASELINE_1_5B:
                marker.update(model_id=BASE_1_5B_MODEL, revision=BASE_1_5B_REVISION, checkpoint_sha256=BASE_1_5B_SHA256,
                              batch_schedule=[{"items": 4, "size": 2}])
                solved = {0, 1}
            else:
                marker.update(batch_size=2)
                if variant == compare.MBPP_JOINT:
                    marker.update(variant=variant, checkpoint_sha256="mbpp-weights")
                solved = {0, 2}
            json_file(path.with_suffix(".done"), marker)
            verdicts = self.root / "scores" / self.task / f"{variant}.jsonl"
            score_sha = rows(verdicts, [{"task_id": k, "passed": k in solved} for k in reversed(range(4))])
            json_file(verdicts.with_suffix(".metadata.json"),
                      dict(evalplus_commit="fixture", total=4, passed=2, generation_sha256=generation_sha,
                           scores_sha256=score_sha))

    def run_pair(self):
        args = ["runner", "report", "core", "--run-dir", str(self.root), "--compare-1-5b", "--tasks", self.task]
        with patch.object(sys, "argv", args):
            runner.main()

    def test_partial_report_keeps_paired_counts_without_overwriting_triple(self):
        self.add_fixture()
        original = self.root / "summary.md"
        original.write_text("original")
        self.run_pair()
        report = json.loads((self.root / f"comparison{self.suffix}.json").read_bytes())
        self.assertEqual(report["models_in_pattern_order"], list(compare.SIZE_COMPARISON))
        pair, = report["datasets"][self.task]["pairs"].values()
        self.assertEqual([pair[k] for k in ("retained", "lost", "gained", "failed_both")], [1, 1, 1, 1])
        self.assertEqual(report["datasets"][self.task]["patterns"], {"00": 1, "01": 1, "10": 1, "11": 1})
        with (self.root / f"paired{self.suffix}.csv").open(newline="", encoding="utf-8") as file:
            table = csv.DictReader(file)
            self.assertEqual(table.fieldnames, ["dataset", "task_id", *compare.SIZE_COMPARISON])
            self.assertEqual(len(list(table)), 4)
        self.assertEqual(original.read_text(), "original")

    def test_mismatched_comparison_protocol_is_rejected(self):
        self.add_fixture()
        path = self.root / "generations" / self.task / f"{BASELINE_1_5B}.done"
        marker = json.loads(path.read_bytes())
        for field, value in (("checkpoint_sha256", "wrong"), ("revision", "wrong"), ("model_id", "wrong"),
                             ("stop_strings", []), ("generation", "sample"), ("dtype", "fp32"),
                             ("max_new_tokens", 64), ("batch_schedule", [{"items": 4, "size": 1}])):
            with self.subTest(field=field):
                json_file(path, {**marker, field: value})
                with self.assertRaises(ValueError):
                    self.run_pair()

    def test_mbpp_comparison_names_both_surgeries_and_uses_same_protocol(self):
        self.add_fixture(compare.MBPP_MODELS)
        args = ["runner", "report", "core", "--run-dir", str(self.root), "--mbpp-calibrated", "--tasks", self.task]
        with patch.object(sys, "argv", args):
            runner.main()
            stem = f"{compare.MBPP_SUFFIX}_{self.task}"
            report = json.loads((self.root / f"comparison{stem}.json").read_bytes())
            self.assertEqual(report["models_in_pattern_order"], list(compare.MBPP_MODELS))
            pairs = report["datasets"][self.task]["pairs"]
            self.assertEqual(len(pairs), 10)
            self.assertIn(f"joint_1536_broad__{compare.MBPP_JOINT}", pairs)
            self.assertIn(compare.MBPP_MODELS[compare.MBPP_JOINT], (self.root / f"summary{stem}.md").read_text(encoding="utf-8"))
            path = self.root / "generations" / self.task / "baseline.done"
            marker = json.loads(path.read_bytes())
            json_file(path, {**marker, "batch_size": 1})
            with self.assertRaisesRegex(ValueError, "batch schedules"):
                runner.main()

    def test_selected_models_do_not_require_a_historical_checkpoint(self):
        variants = ("baseline", compare.MBPP_JOINT)
        self.add_fixture(variants)
        args = ["runner", "report", "core", "--run-dir", str(self.root), "--variants", *variants, "--tasks", self.task]
        with patch.object(sys, "argv", args):
            runner.main()
        stem = f"_baseline_vs_{compare.MBPP_JOINT}_{self.task}"
        report = json.loads((self.root / f"comparison{stem}.json").read_bytes())
        self.assertEqual(report["models_in_pattern_order"], list(variants))
        self.assertNotIn("broad", (self.root / f"summary{stem}.md").read_text(encoding="utf-8"))

    def test_evalplus_watch_explicit_variant_and_legacy_default(self):
        for variant in (*DEFAULT_VARIANTS, BASELINE_1_5B):
            for task in score_evalplus.RELEASES:
                json_file(self.root / "generations" / task / f"{variant}.done", {})
        for flags, variants in (([], DEFAULT_VARIANTS), (["--variant", BASELINE_1_5B], [BASELINE_1_5B])):
            args = ["runner", "score", "evalplus", "--run-dir", str(self.root), "--watch", *flags]
            with self.subTest(flags=flags), patch.object(sys, "argv", args), \
                    patch.object(score_evalplus, "image_info"), patch.object(score_evalplus, "score") as score:
                runner.main()
                calls = [(call.args[2], call.args[4]) for call in score.call_args_list]
                self.assertCountEqual(calls, [(task, v) for task in score_evalplus.RELEASES for v in variants])
                self.assertTrue(all(call.kwargs["resume"] for call in score.call_args_list))


if __name__ == "__main__":
    unittest.main()
