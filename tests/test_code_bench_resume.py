import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks import generate, runner
from neuron_ripper.datasets.mbpp import load_mbpp_calibration
from neuron_ripper.experiments.paper_controls.benchmark import resources


class CodeBenchTimingTest(unittest.TestCase):
    def test_completed_batches_on_both_sides_of_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cruxeval_o" / "budget_norm.jsonl"
            path.parent.mkdir()
            log = path.with_suffix(".progress.log")
            first = ("start 0\n"
                     "budget_norm cruxeval_o: 4/8, 94s, peak reserved 4.43 GiB\n"
                     "Retrying CUDA allocation with batches of 2\n")
            second = ("Retrying CUDA allocation with batches of 2\n"
                      "budget_norm cruxeval_o: 6/8, 30s, peak reserved 4.37 GiB\n"
                      "budget_norm cruxeval_o: 8/8, 56s, peak reserved 4.32 GiB\n")
            log.write_text(first + "start 4\n" + second, encoding="utf-8")
            self.assertEqual(resources(path, 8), {
                "complete_timing": True, "generation_seconds": 150, "peak_reserved_gib": 4.43, "oom_splits": 1,
                "timed_segments": [{"start_rows": 0, "end_rows": 4, "seconds": 94},
                                   {"start_rows": 4, "end_rows": 8, "seconds": 56}]})
            for start in (2, 5):
                with self.subTest(start=start):
                    log.write_text(first + f"start {start}\n" + second, encoding="utf-8")
                    self.assertEqual(resources(path, 8), {"complete_timing": False})


class CodeBenchResumeTest(unittest.TestCase):
    def test_mbpp_variant_checks_local_surgery_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "joint_checkpoint"
            checkpoints = {"joint_1536_broad": Path("broad")}
            with self.assertRaisesRegex(ValueError, "--mbpp-joint-checkpoint"):
                generate.checkpoint_for(generate.MBPP_JOINT, checkpoints)
            checkpoints[generate.MBPP_JOINT] = checkpoint
            with patch.object(generate, "resolve_checkpoint", return_value=checkpoint) as resolve:
                self.assertEqual(generate.checkpoint_for(generate.MBPP_JOINT, checkpoints), checkpoint)
                resolve.assert_called_once_with(checkpoint)
            _, canonical = load_mbpp_calibration()
            report = {"joint_checkpoint_sha256": "weights", "local_checkpoint_sha256": generate.BASE_3B_SHA256,
                      "calibration": "mbpp-train", "ffn_count_per_layer": 1536, "reload_verified": True,
                      "calibration_corpus": {"span": "compute", "pairs_sha256": canonical["pairs_sha256"]}}
            with self.assertRaisesRegex(ValueError, "saved model weights"):
                generate.verify_mbpp_checkpoint(checkpoint, "weights")
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").touch()
            (checkpoint / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "report.json"):
                generate.verify_mbpp_checkpoint(checkpoint, "weights")

            def save(value):
                (root / "report.json").write_text(json.dumps(value), encoding="utf-8")

            save(report)
            generate.verify_mbpp_checkpoint(checkpoint, "weights")
            for key, wrong in (("joint_checkpoint_sha256", "other"), ("local_checkpoint_sha256", "other"),
                               ("ffn_count_per_layer", 512), ("calibration", "broad"), ("reload_verified", False)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    save({**report, key: wrong})
                    generate.verify_mbpp_checkpoint(checkpoint, "weights")
            for key, wrong in (("span", "full"), ("pairs_sha256", "other")):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    save({**report, "calibration_corpus": {**report["calibration_corpus"], key: wrong}})
                    generate.verify_mbpp_checkpoint(checkpoint, "weights")

    def test_check_only_routes_xl_and_keeps_original_suite_default(self):
        cases = [
            ([], generate.DEFAULT_RUN, tuple(generate.ORIGINAL_MODELS), tuple(generate.ORIGINAL_PROMPTS)),
            (["--variants", "baseline", "--tasks", *generate.XL_TASKS],
             generate.humaneval_xl.DEFAULT_RUN_DIR, ("baseline",), generate.XL_TASKS),
            (["--variants", "baseline_1_5b", "--tasks", *generate.TASKS, "--run-dir", "combined"],
             Path("combined"), ("baseline_1_5b",), tuple(generate.TASKS)),
        ]
        for extra_args, expected_root, variants, tasks in cases:
            with (
                self.subTest(tasks=tasks),
                patch("sys.argv", ["runner", "generate", "--check-only", *extra_args]),
                patch.object(generate.humaneval_xl, "verify_prepared") as verify,
                patch.object(generate, "checkpoint_for", return_value=Path(".")),
                patch.object(generate, "local_checkpoint_sha256", return_value=generate.BASE_1_5B_SHA256),
                patch.object(generate, "inspect_series", return_value=(None, [], [], {})) as inspect,
                patch.object(generate.AutoModelForCausalLM, "from_pretrained") as load,
                patch.object(generate.torch, "cuda") as cuda,
            ):
                runner.main()
                self.assertEqual([(c.args[0], c.args[1], c.args[3]) for c in inspect.call_args_list],
                                 [(expected_root, variant, task) for variant in variants for task in tasks])
                self.assertEqual(verify.call_count, int(any(t in generate.XL_TASKS for t in tasks)))
                load.assert_not_called()
                self.assertEqual(cuda.mock_calls, [])

    def test_baseline_1_5b_resolves_its_own_snapshot_and_rejects_incomplete_weights(self):
        checkpoints = {"baseline": Path("3b")}
        with patch.object(generate, "resolve_checkpoint", return_value=Path("1.5b")) as resolve:
            generate.checkpoint_for("baseline_1_5b", checkpoints)
            resolve.assert_called_once_with("Qwen/Qwen2.5-1.5B", revision=generate.BASE_1_5B_REVISION, allow_download=False)
            checkpoints["baseline_1_5b"] = Path("local-1.5b")
            generate.checkpoint_for("baseline_1_5b", checkpoints)
            resolve.assert_called_with(Path("local-1.5b"), revision=generate.BASE_1_5B_REVISION, allow_download=False)
        with (
            patch.object(generate, "checkpoint_for", return_value=Path(".")),
            patch.object(generate, "local_checkpoint_sha256", return_value="incomplete-checkpoint"),
            patch.object(generate.AutoModelForCausalLM, "from_pretrained") as load,
            self.assertRaisesRegex(ValueError, "expected the complete Qwen/Qwen2.5-1.5B checkpoint"),
        ):
            generate.run_generation(None, ["cruxeval_o"], ["baseline_1_5b"], check_only=True)
        load.assert_not_called()

    def test_baseline_1_5b_requires_its_own_protocol_to_resume(self):
        task = "cruxeval_o"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "data" / f"{task}.jsonl").write_text('{"task_id":"a","prompt":"a"}\n', encoding="utf-8")

            def inspect():
                return generate.inspect_series(root, "baseline_1_5b", generate.BASE_1_5B_SHA256, task, None)

            path, _, _, protocol = inspect()
            self.assertEqual(protocol["revision"], generate.BASE_1_5B_REVISION)
            self.assertEqual(protocol["model_id"], generate.BASE_1_5B_MODEL)
            path.parent.mkdir(parents=True)
            row = {"task_id": "a", "completion": "b", "stop_reason": "eos"}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            # Even a dataset from the original suite cannot establish a 1.5B model identity.
            with patch.dict(generate.ORIGINAL_PROMPTS, {task: protocol["dataset_sha256"]}):
                with self.assertRaisesRegex(ValueError, "lack a matching original protocol"):
                    inspect()
            path.with_suffix(".protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            self.assertEqual(inspect()[2], [row])

    def test_completed_mbpp_series_cannot_reuse_broad_marker(self):
        task = "cruxeval_o"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "data" / f"{task}.jsonl").write_text('{"task_id":"a","prompt":"a"}\n', encoding="utf-8")
            args = root, generate.MBPP_JOINT, "weights", task, None
            path, _, _, protocol = generate.inspect_series(*args)
            path.parent.mkdir(parents=True)
            path.write_text('{"task_id":"a","completion":"0","stop_reason":"eos"}\n', encoding="utf-8")
            path.with_suffix(".protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            done = path.with_suffix(".done")
            done.write_text(json.dumps({**protocol, "rows": 1, "variant": "joint_1536_broad"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Completion marker"):
                generate.inspect_series(*args)
            done.write_text(json.dumps({**protocol, "rows": 1}), encoding="utf-8")
            self.assertEqual(len(generate.inspect_series(*args)[2]), 1)

    def test_xl_checks_raw_completion_and_rejects_missing_protocol(self):
        task = "humaneval_xl_ru"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            item = {"task_id": "python/0", "prompt": "def f():\n"}
            (root / "data" / f"{task}.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")

            def inspect():
                return generate.inspect_series(root, "baseline", generate.ORIGINAL_MODELS["baseline"], task, None)

            path, _, _, protocol = inspect()
            self.assertEqual(protocol["batch_schedule"], [{"items": 1, "size": 4}])
            path.parent.mkdir(parents=True)
            body = "    return 3"
            row = dict(task_id="python/0", completion=body, solution=item["prompt"] + body,
                       stop_reason="text_stop", raw_completion=body + "\ndef next_func():")
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lack a matching original protocol"):
                inspect()
            path.with_suffix(".protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            self.assertEqual(inspect()[2], [row])
            row["raw_completion"] = "    return 7"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Raw completion"):
                inspect()

    def test_interrupted_batch_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            items = [{"task_id": str(i), "prompt": f"prompt {i}"} for i in range(3)]
            dataset = root / "data/mbpp_plus.jsonl"
            dataset.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
            model = SimpleNamespace(config=SimpleNamespace(vocab_size=10, intermediate_size=20),
                                    dtype="test", num_parameters=lambda: 99)
            visited = []

            def batch(_model, _tokenizer, pending, _task):
                if pending[0]["task_id"] == "2" and len(visited) == 1:
                    visited.append("interrupted")
                    raise OSError("test interruption")
                visited.append([item["task_id"] for item in pending])
                yield [dict(task_id=item["task_id"], completion=" answer",
                            solution=item["prompt"] + " answer", stop_reason="eos") for item in pending]

            def inspect(fingerprint="test"):
                return generate.inspect_series(root, "baseline", fingerprint, "mbpp_plus", 2)

            with patch.object(generate, "safe_batches", batch), patch.object(generate.torch, "cuda") as cuda:
                cuda.get_device_name.return_value = "test"
                cuda.max_memory_reserved.return_value = 0
                with self.assertRaisesRegex(OSError, "test interruption"):
                    generate.run_task(model, None, root, inspect())
                path, _, saved, _ = inspect()
                self.assertEqual(len(saved), 2)
                self.assertFalse(path.with_suffix(".done").exists())
                with self.assertRaisesRegex(ValueError, "Checkpoint, prompts or settings changed"):
                    inspect("different-checkpoint")
                generate.run_task(model, None, root, inspect())
                self.assertEqual(visited, [["0", "1"], "interrupted", ["2"]])
                self.assertEqual(len(inspect()[2]), 3)
                self.assertEqual(json.loads(path.with_suffix(".done").read_text())["rows"], 3)
