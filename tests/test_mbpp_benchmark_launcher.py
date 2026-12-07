import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from neuron_ripper.experiments.code_benchmarks import BASE_3B_SHA256, runner


class MbppBenchmarkLauncherTests(unittest.TestCase):
    def test_prepare_sets_up_datasets_and_docker_scorers(self):
        with (
            patch.object(runner.evalplus, "prepare") as evalplus,
            patch.object(runner.cruxeval, "prepare") as crux,
            patch.object(runner.humaneval_xl, "prepare") as xl,
            patch.object(runner.evalplus, "build_image") as build,
            patch.object(runner.subprocess, "run") as docker,
        ):
            runner.main(["prepare"])
        evalplus.assert_called_once_with(runner.evalplus.DEFAULT_RUN_DIR, archive_dir=None, offline=False)
        crux.assert_called_once_with(runner.cruxeval.DEFAULT_RUN_DIR, offline=False)
        xl.assert_called_once_with(runner.humaneval_xl.DEFAULT_RUN_DIR, offline=False)
        build.assert_called_once_with(runner.evalplus.DEFAULT_IMAGE)
        docker.assert_called_once_with(["docker", "pull", runner.cruxeval.DEFAULT_IMAGE], check=True)

    def test_check_without_new_checkpoint_only_inspects_controls(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "SURGERY", Path(tmp) / "pending"),
            patch.object(runner.evalplus, "image_info", return_value={"Id": "eval"}),
            patch.object(runner.cruxeval, "docker_image_id", return_value="python"),
            patch.object(runner.evalplus, "verified_inputs"),
            patch.object(runner.cruxeval, "upstream_file"),
            patch.object(runner, "generate") as generate,
        ):
            runner.main(["check"])
        self.assertEqual(generate.call_count, 2)
        for invocation in generate.call_args_list:
            self.assertTrue(invocation.kwargs["check_only"])
            self.assertEqual(invocation.args[2], ["baseline"])

    def test_all_reuses_published_surgery_and_selects_public_pair_for_both_suites(self):
        with tempfile.TemporaryDirectory() as tmp:
            surgery = Path(tmp)
            checkpoint = surgery / "joint_checkpoint"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
            (checkpoint / "config.json").write_text("{}", encoding="utf-8")
            _, corpus = runner.load_mbpp_calibration()
            report = dict(joint_checkpoint_sha256=runner.local_checkpoint_sha256(checkpoint),
                          local_checkpoint_sha256=BASE_3B_SHA256, calibration="mbpp-train",
                          ffn_count_per_layer=1536, reload_verified=True,
                          calibration_corpus={"span": "compute", "pairs_sha256": corpus["pairs_sha256"]})
            (surgery / "report.json").write_text(json.dumps(report), encoding="utf-8")
            with (
                patch.object(runner, "SURGERY", surgery),
                patch.object(runner, "generate") as generate,
                patch.object(runner.evalplus, "score_run") as evalplus,
                patch.object(runner.cruxeval, "score_run") as crux,
                patch.object(runner.humaneval_xl, "score_run") as xl,
                patch.object(runner.report, "write_report") as core_report,
                patch.object(runner.xl_report, "write_report") as xl_report,
                patch.object(runner.subprocess, "run") as process,
            ):
                runner.main(["all"])
            process.assert_not_called()
            core_dir = runner.evalplus.DEFAULT_RUN_DIR
            xl_dir = runner.humaneval_xl.DEFAULT_RUN_DIR
            variants = runner.PUBLIC_PAIR
            self.assertEqual(generate.call_args_list, [
                call(core_dir, runner.CORE_TASKS, variants, mbpp_joint_checkpoint=checkpoint),
                call(xl_dir, runner.humaneval_xl.TASKS, variants, mbpp_joint_checkpoint=checkpoint),
            ])
            evalplus.assert_called_once_with(core_dir, variants)
            crux.assert_called_once_with(core_dir, variants)
            xl.assert_called_once_with(xl_dir, variants)
            core_report.assert_called_once_with(core_dir, variants=variants)
            xl_report.assert_called_once_with(xl_dir, variants=variants)
