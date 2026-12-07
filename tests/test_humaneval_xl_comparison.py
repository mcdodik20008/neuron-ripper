import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_ripper.experiments.code_benchmarks.humaneval_xl import report as xl
from neuron_ripper.experiments.code_benchmarks.humaneval_xl import REVISION


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        text = "".join(json.dumps(row) + "\n" for row in value)
    else:
        text = json.dumps(value)
    path.write_text(text, encoding="utf-8")


def make_fixture(root, variants=xl.DEFAULT_VARIANTS):
    manifest = {"pairs": 80, "revision": REVISION, "languages": {}}
    for lang in xl.LANGUAGES:
        task = f"humaneval_xl_{lang}"
        dataset = root / "data" / f"{task}.jsonl"
        official = root / "data" / f"{task}_tasks.jsonl"
        prompts = [{"task_id": key, "prompt": f"{lang} synthetic prompt {key}"} for key in xl.IDS]
        save(dataset, prompts)
        tasks = [dict(p, test=f"synthetic test {p['task_id']}", entry_point="example") for p in prompts]
        save(official, tasks)
        manifest["languages"][lang] = {"prompts_sha256": xl.sha256(dataset), "tasks_sha256": xl.sha256(official)}
        for model in variants:
            generation = root / "generations" / task / f"{model}.jsonl"
            score = root / "scores" / task / f"{model}.jsonl"
            completed = [{"task_id": p["task_id"], "completion": "synthetic output",
                          "raw_completion": "synthetic outputEND"} for p in prompts]
            save(generation, completed if lang == "en" else reversed(completed))
            marker = {
                "rows": 80, "task": task, "dataset_sha256": xl.sha256(dataset), "checkpoint_sha256": model,
                "generation": "greedy direct base prompt, one attempt", "max_new_tokens": 40, "stop_strings": ["END"],
                "batch_schedule": [{"items": 80, "size": 1}], "dtype": "torch.bfloat16",
            }
            if model == xl.BASELINE_1_5B:
                marker.update(checkpoint_sha256=xl.BASE_1_5B_SHA256, revision=xl.BASE_1_5B_REVISION,
                              model_id=xl.BASE_1_5B_MODEL)
            if model == xl.MBPP_JOINT:
                marker["variant"] = model
            save(generation.with_suffix(".done"), marker)
            scores = []
            for index, key in enumerate(xl.IDS):
                en, ru = [(True, True), (True, False), (False, True), (False, False)][index % 4]
                if model == "joint_1536_broad" and index <= 4:
                    en, ru = [(True, False), (False, True), (False, False), (True, True), (True, False)][index]
                if model == xl.BASELINE_1_5B:
                    en, ru = index % 8 == 3, index % 8 != 2
                scores.append({"task_id": key, "passed": en if lang == "en" else ru})
            save(score, reversed(scores))
            save(score.with_suffix(".metadata.json"), {
                "task": task, "variant": model, "total": 80, "passed": sum(x["passed"] for x in scores),
                "dataset_sha256": xl.sha256(dataset), "tasks_sha256": xl.sha256(official),
                "scores_sha256": xl.sha256(score), "generation_sha256": xl.sha256(generation),
                "checkpoint_sha256": marker["checkpoint_sha256"], "revision": REVISION,
                "executor_sha256": xl.EXECUTOR_HASH,
                "image_id": "sha256:synthetic", "timeout_seconds": 15,
            })
    save(root / "data/humaneval_xl_metadata.json", manifest)


class HumanEvalXLComparisonTest(unittest.TestCase):
    def setUp(self):
        verifier = patch.object(xl, "verify_prepared", side_effect=lambda run:
                                json.loads((run / "data/humaneval_xl_metadata.json").read_bytes()))
        self.verify = verifier.start()
        self.addCleanup(verifier.stop)

    def test_exact_paired_transitions_language_delta_and_generation_locations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            xl.write_report(root)
            self.verify.assert_called_once_with(root)
            report = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(report["n_pairs"], 80)
            joint = report["models"]["joint_1536_broad"]
            self.assertEqual(joint["outcomes"], {"both": 19, "en_only": 21, "ru_only": 20, "neither": 20})
            self.assertEqual(joint["pass_at_1_pct"], {"en": 50.0, "ru": 48.75})
            difference = report["model_comparisons"]["baseline__joint_1536_broad"]
            self.assertEqual(difference["transition_ids"]["both"]["en_only"], ["python/0", "python/4"])
            self.assertEqual((difference["languages"]["ru"]["lost"], difference["languages"]["ru"]["gained"]), (3, 2))
            self.assertEqual(difference["delta_ru_minus_delta_en_pp"], -1.25)
            unchanged = report["model_comparisons"]["baseline__vocab_only"]
            self.assertEqual(unchanged["transition_ids"]["both"]["en_only"], [])
            with (root / "paired.csv").open(encoding="utf-8", newline="") as src:
                rows = list(csv.DictReader(src))
            self.assertEqual(len(rows), 80 * 3)
            first = rows[0]
            self.assertEqual((first["task_id"], first["outcome"]), ("python/0", "both"))
            self.assertTrue(first["en_raw"].endswith("baseline.jsonl:1"))
            self.assertTrue(first["ru_raw"].endswith("baseline.jsonl:80"))
            self.assertIn("python/0, python/4", (root / "summary.md").read_text(encoding="utf-8"))

    def test_missing_pairs_cannot_replace_existing_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            summary = root / "summary.md"
            summary.write_text("previous report", encoding="utf-8")
            score = root / "scores/humaneval_xl_ru/baseline.jsonl"
            rows = [json.loads(line) for line in score.read_text(encoding="utf-8").splitlines()]
            rows[-1]["task_id"] = "python/999"
            save(score, rows)
            with self.assertRaisesRegex(ValueError, "expected 80 distinct paired task IDs"):
                xl.write_report(root)
            self.assertEqual(summary.read_text(encoding="utf-8"), "previous report")

    def test_control_pair_uses_only_two_models_and_reports_joint_minus_control(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root, (xl.BASELINE_1_5B, xl.JOINT))
            summary_path = xl.write_report(root, "control")
            summary = summary_path.read_text(encoding="utf-8")
            self.assertEqual(summary_path.name, "summary_1_5b_vs_joint.md")
            self.assertFalse((root / "summary.md").exists())
            report = json.loads((root / "comparison_1_5b_vs_joint.json").read_bytes())
            self.assertEqual(list(report["models"]), [xl.BASELINE_1_5B, xl.JOINT])
            self.assertEqual(len(report["model_comparisons"]), 1)
            comparison = report["model_comparisons"]["baseline_1_5b__joint_1536_broad"]
            self.assertEqual((comparison["before"], comparison["after"]), (xl.BASELINE_1_5B, xl.JOINT))
            for lang, lost, gained, delta, control_abs, joint_abs in (
                ("en", 9, 39, 37.5, "10/80 (12.50%)", "40/80 (50.00%)"),
                ("ru", 40, 9, -38.75, "70/80 (87.50%)", "39/80 (48.75%)"),
            ):
                stats = comparison["languages"][lang]
                self.assertEqual((stats["lost"], stats["gained"], stats["delta_pp"]), (lost, gained, delta))
                lo, hi = stats["delta_ci95_pp"]
                self.assertLess(lo, delta)
                self.assertGreater(hi, delta)
                self.assertGreater(lo * hi, 0)
                self.assertIn(f"| {lang.upper()} | {control_abs} | {joint_abs} | {delta:+.2f} | "
                              f"[{lo:+.2f}, {hi:+.2f}] | {lost} | {gained} |", summary)
            with (root / "paired_1_5b_vs_joint.csv").open(encoding="utf-8", newline="") as src:
                self.assertEqual(sum(1 for _ in csv.DictReader(src)), 160)

    def test_four_models_write_separate_comparisons_and_preserve_historical_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root, (xl.BASELINE_1_5B, *xl.DEFAULT_VARIANTS))
            for name in ("summary.md", "paired.csv", "comparison.json"):
                (root / name).write_bytes(b"existing")
            summary = xl.write_report(root, "all").read_text(encoding="utf-8")
            report = json.loads((root / "comparison_with_1_5b.json").read_bytes())
            self.assertEqual(len(report["models"]), 4)
            self.assertEqual(len(report["model_comparisons"]), 6)
            self.assertIn("baseline_1_5b__joint_1536_broad", report["model_comparisons"])
            self.assertIn("(paired_with_1_5b.csv)", summary)
            self.assertIn("(comparison_with_1_5b.json)", summary)
            with (root / "paired_with_1_5b.csv").open(encoding="utf-8", newline="") as src:
                self.assertEqual(sum(1 for _ in csv.DictReader(src)), 320)
            for name in ("summary.md", "paired.csv", "comparison.json"):
                self.assertEqual((root / name).read_bytes(), b"existing")

    def test_control_mode_checks_official_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root, (xl.BASELINE_1_5B, xl.JOINT))
            path = root / "generations/humaneval_xl_en/baseline_1_5b.done"
            original = json.loads(path.read_bytes())
            for key in ("checkpoint_sha256", "revision", "model_id"):
                with self.subTest(key=key):
                    save(path, {**original, key: "unexpected"})
                    with self.assertRaisesRegex(ValueError, key):
                        xl.make_report(root, "control")

    def test_mbpp_mode_compares_with_broad_and_both_baselines(self):
        with tempfile.TemporaryDirectory() as temp, patch("neuron_ripper.experiments.code_benchmarks.report.BOOTSTRAP_REPLICATES", 100):
            root = Path(temp)
            make_fixture(root, xl.MBPP_MODELS)
            summary_path = xl.write_report(root, "mbpp")
            report = json.loads((root / f"comparison{xl.MBPP_SUFFIX}.json").read_bytes())
            self.assertEqual(summary_path.name, f"summary{xl.MBPP_SUFFIX}.md")
            self.assertEqual(len(report["model_comparisons"]), 10)
            self.assertIn(f"{xl.JOINT}__{xl.MBPP_JOINT}", report["model_comparisons"])
            self.assertIn(f"{xl.BASELINE_1_5B}__{xl.MBPP_JOINT}", report["model_comparisons"])
            self.assertIn(xl.MBPP_MODELS[xl.MBPP_JOINT], summary_path.read_text(encoding="utf-8"))

    def test_selected_pair_without_broad(self):
        for variants in (("baseline", xl.MBPP_JOINT), (xl.BASELINE_1_5B, "vocab_only")):
            with self.subTest(variants=variants), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                make_fixture(root, variants)
                summary = xl.write_report(root, variants=variants)
                self.assertEqual(summary.name, "summary_" + "_vs_".join(variants) + ".md")
                self.assertNotIn("joint_1536_broad", summary.read_text(encoding="utf-8"))

    def test_rejects_stale_scorer_metadata_after_editing_generation_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            generation = root / "generations/humaneval_xl_en/baseline.jsonl"
            generation.write_bytes(generation.read_bytes().replace(b"synthetic output", b"different output"))
            with self.assertRaisesRegex(ValueError, "generation_sha256"):
                xl.make_report(root)

    def test_rejects_mismatched_generation_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            marker = root / "generations/humaneval_xl_ru/baseline.done"
            meta = json.loads(marker.read_bytes())
            for key, value in (("batch_schedule", [{"items": 80, "size": 4}]), ("dtype", "torch.float32")):
                with self.subTest(key=key):
                    save(marker, {**meta, key: value})
                    with self.assertRaisesRegex(ValueError, "Generation settings differ"):
                        xl.make_report(root)

    def test_prepared_data_failure_stops_report_before_reading_any_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.verify.side_effect = ValueError("Invalid prepared data")
            with self.assertRaisesRegex(ValueError, "Invalid prepared data"):
                xl.write_report(root)
            self.verify.assert_called_once_with(root)
            self.assertFalse((root / "summary.md").exists())
