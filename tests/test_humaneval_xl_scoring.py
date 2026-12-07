import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks import humaneval_xl as scorer


class HumanEvalXLScoringTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.problem = {
            "task_id": "python/fixture",
            "prompt": 'def square(x):\n    """Квадрат аргумента."""\n',
            "entry_point": "square",
            "test": "def check(f):\n    assert f(3) == 9",
            "canonical_solution": "    return x*x",
        }
        self.completion = "    return x ** 2\n"
        self.generation = {"task_id": self.problem["task_id"], "completion": self.completion,
                           "solution": self.problem["prompt"] + self.completion,
                           "raw_completion": self.completion + "\ndef unrelated():"}
        self.task = "humaneval_xl_ru"
        self.variant = "vocab_only"
        self.source = self.root / "data" / f"{self.task}_tasks.jsonl"
        self.source.parent.mkdir()
        self.source.write_bytes(self.json_line(self.problem))
        prompt = {k: self.problem[k] for k in ("task_id", "prompt")}
        prompts = self.root / "data" / f"{self.task}.jsonl"
        prompts.write_bytes(self.json_line(prompt))
        p_digest = self.digest(prompts.read_bytes())
        self.metadata = {"revision": "fixture",
                         "languages": {"ru": {"prompts_sha256": p_digest, "tasks_sha256": self.digest(self.source.read_bytes())}}}
        self.gen_path = self.root / "generations" / self.task / f"{self.variant}.jsonl"
        self.gen_path.parent.mkdir(parents=True)
        self.gen_bytes = self.json_line(self.generation)
        self.gen_path.write_bytes(self.gen_bytes)
        self.marker = {"task": self.task, "rows": 1, "dataset_sha256": p_digest, "checkpoint_sha256": "fixture-model"}
        self.gen_path.with_suffix(".done").write_bytes(self.json_line(self.marker))

    @staticmethod
    def json_line(row):
        return (json.dumps(row, ensure_ascii=False) + "\r\n").encode()

    @staticmethod
    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def score(self):
        scorer.score_series(self.root, self.task, self.variant, self.metadata, "test-image")

    def test_exact_suffix_and_no_reference_transmitted(self):
        def verify_inputs(inputs, executor, image):
            problem = {k: self.problem[k] for k in ("task_id", "entry_point", "prompt", "test")}
            self.assertEqual(inputs, [{"problem": problem, "completion": self.completion}])
            self.assertEqual(image, "test-image")
            return [{"task_id": self.problem["task_id"], "passed": True, "result": "passed"}], "sha256:image"

        with patch.object(scorer, "score_in_docker", side_effect=verify_inputs):
            self.score()
        output = self.root / "scores" / self.task / f"{self.variant}.jsonl"
        result = json.loads(output.with_suffix(".metadata.json").read_bytes())
        self.assertEqual(scorer.jsonl_rows(output.read_bytes()),
                         [{"task_id": self.problem["task_id"], "passed": True, "result": "passed"}])
        self.assertEqual((result["total"], result["passed"]), (1, 1))
        self.assertEqual(result["generation_sha256"], self.digest(self.gen_bytes))
        self.assertEqual(result["scores_sha256"], self.digest(output.read_bytes()))
        self.assertEqual(result["image_id"], "sha256:image")

    def test_rejects_missing_duplicate_or_mixed_language_samples(self):
        for rows in ([], [self.generation] * 2, [{**self.generation, "task_id": "other"}],
                     [{**self.generation, "solution": "wrong prompt"}],
                     [{**self.generation, "completion": None}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                scorer.build_inputs([self.problem], rows)

    def test_resume_reuses_matching_scores_and_rescores_for_a_different_image_or_checkpoint(self):
        image_id = "sha256:fixture1"
        def fake_docker(*_):
            return [{"task_id": self.problem["task_id"], "passed": True, "result": "passed"}], image_id

        def resume():
            scorer.score_series(self.root, self.task, self.variant, self.metadata, "test-tag", resume=True)

        with patch.object(scorer, "score_in_docker", side_effect=fake_docker) as docker, \
                patch.object(scorer, "docker_image_id", side_effect=lambda _: image_id):
            resume()
            resume()
            self.assertEqual(docker.call_count, 1)
            image_id = "sha256:fixture2"
            resume()
            resume()
            self.assertEqual(docker.call_count, 2)
            self.gen_path.with_suffix(".done").write_bytes(self.json_line({**self.marker, "checkpoint_sha256": "other"}))
            resume()
            self.assertEqual(docker.call_count, 3)

    def test_incomplete_or_stale_marker_and_changed_tests_do_not_start_docker(self):
        marker = self.gen_path.with_suffix(".done")
        with patch.object(scorer, "score_in_docker") as docker:
            marker.unlink()
            with self.assertRaises(FileNotFoundError):
                self.score()
            for change in ({"task": "humaneval_xl_en"}, {"dataset_sha256": "stale"}, {"rows": 0}):
                with self.subTest(change=change):
                    marker.write_bytes(self.json_line({**self.marker, **change}))
                    with self.assertRaisesRegex(ValueError, "completion marker"):
                        self.score()
            self.source.write_bytes(self.json_line({**self.problem, "test": "changed"}))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.score()
            docker.assert_not_called()

    def test_bad_executor_is_rejected_and_interrupt_cleans_up_our_container(self):
        exe = self.root / "executor.py"
        exe.write_bytes(b"fixture")
        with patch.object(scorer.subprocess, "check_output") as inspect_image:
            with self.assertRaisesRegex(ValueError, "executor SHA-256"):
                scorer.score_in_docker([], exe, "image")
            inspect_image.assert_not_called()
        with patch.object(scorer, "EXECUTOR_HASH", self.digest(exe.read_bytes())), \
                patch.object(scorer.subprocess, "check_output", return_value="sha256:fixture\n"), \
                patch.object(scorer.subprocess, "run", side_effect=[KeyboardInterrupt(), None]) as run:
            with self.assertRaises(KeyboardInterrupt):
                scorer.score_in_docker([], exe, "image")
            start, cleanup = [call.args[0] for call in run.call_args_list]
            name = start[start.index("--name") + 1]
            self.assertRegex(name, r"^neuron-ripper-humaneval-xl-[a-f0-9]{32}$")
            self.assertIn("--network=none", start)
            self.assertIn("--read-only", start)
            self.assertEqual(cleanup, ["docker", "rm", "--force", name])


if __name__ == "__main__":
    unittest.main()
