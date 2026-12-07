import hashlib
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from neuron_ripper.datasets import mbpp as data
from neuron_ripper.experiments.joint_surgery import runner


def write_corpus(directory, *, change_rows=None, change_manifest=None):
    rows = [{"task_id": f"Mbpp/{601 + i}", "prompt": "Do it.\n", "solution": "pass\n"}
            for i in range(data.TARGET_COUNT)]
    if change_rows:
        change_rows(rows)
    pairs = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (directory / "pairs.jsonl").write_bytes(pairs)
    manifest = {
        "source": data.DATASET_ID, "revision": data.REVISION, "config": "full", "split": "train",
        "schema_version": 1, "source_sha256": data.SOURCE_SHA256, "count": data.TARGET_COUNT,
        "pairs_sha256": hashlib.sha256(pairs).hexdigest(), "selected_ids": [row["task_id"] for row in rows],
    }
    manifest.update(change_manifest or {})
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class JointMbppCalibrationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_prepared_corpus_produces_a_single_python_span_profile(self):
        manifest = write_corpus(self.directory)
        manifest_hash = hashlib.sha256((self.directory / "manifest.json").read_bytes()).hexdigest()
        for span in ("full", "read", "compute", None):
            with self.subTest(span=span):
                criterion, metadata = runner._prepare_mbpp_profile("mbpp-train", self.directory, span)
                self.assertEqual(criterion.span, span or "compute")
                self.assertEqual(criterion.name, "python_" + criterion.span)
                self.assertEqual(criterion.pairs, (("Do it.\n", "pass\n"),) * 128)
                self.assertEqual(metadata["pairs_sha256"], manifest["pairs_sha256"])
                self.assertEqual(metadata["manifest_sha256"], manifest_hash)

    def test_rejects_mismatched_corpus_before_accessing_model(self):
        invalid = {
            "source": "elsewhere", "source_sha256": "0" * 64, "revision": "main", "split": "test",
            "schema_version": True, "count": 5, "pairs_sha256": "0" * 64, "selected_ids": ["Mbpp/1"],
        }
        with patch.object(runner, "_resolve_snapshot", side_effect=AssertionError("attempted to load model")) as resolve:
            for field, value in invalid.items():
                with self.subTest(field=field):
                    write_corpus(self.directory, change_manifest={field: value})
                    with self.assertRaisesRegex(ValueError, field):
                        runner.run(self.directory, calibration="mbpp-train", calibration_dir=self.directory)
            resolve.assert_not_called()

    def test_rejects_duplicate_ids_even_with_matching_hash_and_manifest(self):
        def duplicate(rows):
            rows[-1]["task_id"] = rows[0]["task_id"]

        write_corpus(self.directory, change_rows=duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            data.load_mbpp_calibration(self.directory)

    def test_rejects_ids_outside_official_train_even_if_manifest_agrees(self):
        for task_id in ("Mbpp/600", "Mbpp/975", "Mbpp/0601", 601):
            with self.subTest(task_id=task_id):
                def replace_first(rows):
                    rows[0]["task_id"] = task_id

                write_corpus(self.directory, change_rows=replace_first)
                with self.assertRaisesRegex(ValueError, "full/train task_id"):
                    data.load_mbpp_calibration(self.directory)

    def test_historical_modes_with_local_prompts_are_rejected(self):
        for mode in ("narrow", "broad", "broad4"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "mbpp-train"):
                    runner._prepare_mbpp_profile(mode, None, None)

    def test_offline_ppl_requires_the_same_wikipedia_data_as_online_evaluation(self):
        samples_dir = self.directory / "data"
        samples_dir.mkdir()
        with patch.object(runner, "PROJECT_ROOT", self.directory):
            with self.assertRaisesRegex(FileNotFoundError, "wiki_eval.json"):
                runner._load_raw_ppl_texts("ru", target_tokens=100, offline=True)
            samples = ["first article", "second article"]
            (samples_dir / "wiki_eval.json").write_text(json.dumps({"ru": samples}), encoding="utf-8")
            for offline in (True, False):
                self.assertEqual(runner._load_raw_ppl_texts("ru", target_tokens=100, offline=offline), samples)

    def test_runner_passes_only_mbpp_to_measure_and_reports_actual_token_counts(self):
        manifest = write_corpus(self.directory)
        model, tokenizer = Mock(), Mock()
        model.config.model_type = "qwen2"
        tokenizer.backend_tokenizer = Tokenizer(models.BPE())
        tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()
        tokenizer.encode.side_effect = lambda text, *, add_special_tokens: list(text)
        tokenizer.return_value.to.return_value = {}
        tokenizer.decode.return_value = "stub"
        model.generate.return_value = [[0]]
        metrics = dict(
            vocab_size=10, intermediate_size=4, unique_parameters=50, tied_embeddings=True,
            disk_mb=1, weights_vram_mb=1, peak_vram_mb=1, prefill_tok_s=1, decode_tok_s_b1=1, decode_tok_s_b8=1,
            ru_ppl=10, en_ppl=20,
        )
        evaluate = Mock(return_value=metrics)
        save_checkpoint = Mock(return_value="joint")
        with ExitStack() as mocks:
            measure = mocks.enter_context(patch.object(
                runner.SpanRmsCriterion, "measure", autospec=True,
                return_value=torch.tensor([[3.0, 1.0, 4.0, 2.0]]),
            ))
            compact = mocks.enter_context(patch.object(runner, "compact_ffn", return_value=None))
            mocks.enter_context(patch.object(runner.AutoTokenizer, "from_pretrained", return_value=tokenizer))
            for name, result in {
                "_resolve_snapshot": self.directory, "local_checkpoint_sha256": "source",
                "_load_raw_ppl_texts": ["held out"], "load_model": (model, tokenizer),
                "plan_from_checkpoint_dir": SimpleNamespace(padded_vocab_size=10),
                "compact_vocab": None, "down_proj_col_norms": torch.tensor([[2.0, 4.0, 2.0, 1.0]]),
            }.items():
                mocks.enter_context(patch.object(runner, name, return_value=result))
            mocks.enter_context(patch.multiple(
                runner, _evaluate_stage=evaluate,
                save_pruned_checkpoint=save_checkpoint,
            ))
            runner.run(self.directory, calibration_dir=self.directory, save_vocab_only=True, ffn_count=1, device="cpu")
        criterion = measure.call_args.args[0]
        measure.assert_called_once_with(criterion, model, tokenizer)
        self.assertEqual(criterion.name, "python_compute")
        compact.assert_called_once_with(model, {0: [3]})
        self.assertEqual([call.kwargs["ru_texts"] for call in evaluate.call_args_list], [["held out"]] * 3)
        report = json.loads((self.directory / "report.json").read_bytes())
        self.assertEqual(report["sanity_generation"]["prompt"], "held out")
        self.assertEqual(Path(report["vocab_only_checkpoint_dir"]), self.directory / "vocab_only_checkpoint")
        self.assertEqual(save_checkpoint.call_args_list[0].args[-1], self.directory / "vocab_only_checkpoint")
        corpus = report["calibration_corpus"]
        self.assertEqual(corpus["pairs_sha256"], manifest["pairs_sha256"])
        self.assertEqual(corpus["span"], "compute")
        self.assertEqual(corpus["token_counts"], {"full": 12 * 128, "read": 6 * 128, "compute": 6 * 128})
        self.assertEqual(corpus["measured_tokens"], 6 * 128)
        summary = (self.directory / "summary.md").read_text(encoding="utf-8")
        self.assertIn("python_compute", summary)
        self.assertIn("768 positions to RMS", summary)
        self.assertIn("wikimedia/wikipedia", summary)
        self.assertNotIn("Reasoning Acc", summary)

    def test_native_vocabulary_survives_ffn_pruning_and_reload(self):
        source = self.directory / "base"
        source.mkdir()
        out = self.directory / "out"
        out.mkdir()
        write_corpus(self.directory)
        backend = Tokenizer(models.Unigram([("<unk>", 0.0), ("</s>", 0.0), ("a", -1.0)], unk_id=0))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="</s>",
                                           pad_token="</s>", additional_special_tokens=["<turn>"])
        tokenizer.chat_template = "{% for m in messages %}<turn>{{m.content}}{% endfor %}"
        tokenizer.save_pretrained(source)
        config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                             bos_token_id=1, eos_token_id=1, pad_token_id=1)
        LlamaForCausalLM(config).save_pretrained(source)
        speed = dict(weights_vram_mb=0, peak_vram_mb=0, prefill_tok_s=1, decode_tok_s_b1=1, decode_tok_s_b8=1)
        with patch.object(runner, "benchmark_speed_and_vram", return_value=speed), \
                patch.object(runner, "_load_raw_ppl_texts", return_value=["a a a a"]), \
                patch.object(runner, "plan_from_checkpoint_dir", side_effect=AssertionError("unexpected BPE pruning")):
            runner.run(out, model_id=str(source), calibration_dir=self.directory, ffn_count=4,
                       ppl_tokens=4, offline=True, device="cpu", dtype="float32")

        report = json.loads((out / "report.json").read_bytes())
        self.assertEqual(list(report["stages"]), ["baseline", "mlp_only"])
        self.assertTrue(report["reload_verified"])
        self.assertEqual(report["stages"]["mlp_only"]["intermediate_size"], 12)
        self.assertEqual(report["calibration_corpus"]["tokenizer_stage"], "original")
        restored = AutoTokenizer.from_pretrained(out / "joint_checkpoint", local_files_only=True)
        self.assertEqual(restored.get_vocab(), tokenizer.get_vocab())
        self.assertEqual(restored.all_special_ids, tokenizer.all_special_ids)
        self.assertEqual(restored.chat_template, tokenizer.chat_template)
