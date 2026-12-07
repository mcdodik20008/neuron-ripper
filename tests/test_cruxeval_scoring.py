import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks import cruxeval as scorer


class CruxEvalScoringTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prompts = self.root / "data/cruxeval_o.jsonl"
        self.prompts.parent.mkdir()
        prompt_bytes = b'{"task_id":"example","prompt":"synthetic"}\n'
        self.prompts.write_bytes(prompt_bytes)
        fingerprint = hashlib.sha256(prompt_bytes).hexdigest()
        self.enterContext(patch.object(scorer, "PROMPTS_SHA256", fingerprint))
        self.marker = {"task": "cruxeval_o", "rows": 800, "dataset_sha256": fingerprint}
        self.inputs = self.root / "generations/cruxeval_o/baseline.jsonl"
        self.inputs.parent.mkdir(parents=True)
        self.docs = [{"id": f"example_{i}"} for i in range(800)]
        lines = [json.dumps({"task_id": d["id"], "completion": "synthetic"}) for d in self.docs]
        self.original = ("\r\n".join(lines) + "\r\n").encode("utf-8-sig")
        self.inputs.write_bytes(self.original)
        self.verdicts = [{"task_id": d["id"], "passed": i % 2 == 0} for i, d in enumerate(self.docs)]

    def score(self):
        scorer.score_variant(self.root, "baseline", self.docs, self.root / "unused.py", "mock-image", wait=False)

    def write_marker(self, **updates):
        self.inputs.with_suffix(".done").write_text(json.dumps({**self.marker, **updates}), encoding="utf-8")

    def test_requires_matching_marker_without_wait(self):
        with patch.object(scorer.subprocess, "run") as docker:
            with self.assertRaises(FileNotFoundError):
                self.score()
            for change in ({"task": "other"}, {"rows": 799}, {"dataset_sha256": "stale"}):
                with self.subTest(change=change):
                    self.write_marker(**change)
                    with self.assertRaisesRegex(ValueError, "completion marker"):
                        self.score()
            stale = b"changed prompts"
            self.prompts.write_bytes(stale)
            self.write_marker(dataset_sha256=hashlib.sha256(stale).hexdigest())
            with self.assertRaisesRegex(ValueError, "prompt fingerprint"):
                self.score()
            docker.assert_not_called()

    def test_sidecar_describes_the_exact_bytes_passed_to_the_worker(self):
        self.write_marker()

        def fake_docker(cmd, *, input, **kwargs):
            payload = scorer.jsonl_rows(input.encode("utf-8"))
            self.assertEqual([r["id"] for r in payload], [d["id"] for d in self.docs])
            self.assertTrue(all(r["completion"] == "synthetic" for r in payload))
            self.inputs.write_bytes(b"file changed during scoring")
            return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, self.verdicts)), "")

        with patch.object(scorer.subprocess, "run", side_effect=fake_docker):
            self.score()
        path = self.root / "scores/cruxeval_o/baseline.jsonl"
        raw = path.read_bytes()
        self.assertEqual(scorer.jsonl_rows(raw), self.verdicts)
        metadata = json.loads(path.with_suffix(".metadata.json").read_bytes())
        self.assertEqual(metadata["generation_sha256"], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(metadata["scores_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(metadata["revision"], scorer.REVISION)
        self.assertEqual((metadata["total"], metadata["passed"]), (800, 400))

    def test_interrupt_only_removes_the_container_created_by_this_call(self):
        self.write_marker()
        with patch.object(scorer.subprocess, "run", side_effect=[KeyboardInterrupt(), None]) as docker:
            with self.assertRaises(KeyboardInterrupt):
                self.score()
        launch, cleanup = [call.args[0] for call in docker.call_args_list]
        name = launch[launch.index("--name") + 1]
        self.assertRegex(name, r"^neuron-ripper-cruxeval-[a-f0-9]{32}$")
        self.assertEqual(cleanup, ["docker", "rm", "--force", name])
        self.assertFalse((self.root / "scores").exists())

    def test_resume_reuses_verified_scores_and_repairs_missing_or_stale_artifacts(self):
        self.write_marker()
        def resume():
            scorer.score_variant(self.root, "baseline", self.docs, self.root / "unused.py",
                                 scorer.DEFAULT_IMAGE, wait=False, resume=True)

        with patch.object(scorer, "score_in_docker", return_value=self.verdicts) as docker:
            resume()
            resume()
            self.assertEqual(docker.call_count, 1)
            path = self.root / "scores/cruxeval_o/baseline.jsonl"
            meta = path.with_suffix(".metadata.json")
            for change in (
                lambda: meta.unlink(),
                lambda: meta.write_bytes(b"invalid JSON"),
                lambda: path.write_bytes(b""),
                lambda: meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "passed": 0})),
                lambda: self.inputs.write_bytes(self.original + b"\n"),
            ):
                docker.reset_mock()
                change()
                resume()
                docker.assert_called_once()
                resume()
                docker.assert_called_once()
