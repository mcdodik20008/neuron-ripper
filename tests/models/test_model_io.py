import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)

from neuron_ripper.models.checkpoints.resolve import resolve_checkpoint
from neuron_ripper.models.loader import load_model


class ModelIoTest(unittest.TestCase):
    def test_local_checkpoint_runs_on_available_devices_without_the_hub(self):
        config = Qwen2Config(
            vocab_size=6, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        )
        backend = Tokenizer(WordLevel({"[UNK]": 0, "test": 1}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        with TemporaryDirectory() as temp, patch("huggingface_hub.snapshot_download") as download:
            folder = Path(temp)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(13)
                original = Qwen2ForCausalLM(config).eval()
            original.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
            expected = logits_last(original, [1, 1])
            devices = ["cpu"]
            if torch.cuda.is_available():
                devices.append("cuda")
            if torch.backends.mps.is_available():
                devices.append("mps")
            for device in devices:
                with self.subTest(device=device):
                    model, loaded_tokenizer = load_model(folder, device=device, allow_download=True)
                    ids = loaded_tokenizer("test test", add_special_tokens=False)["input_ids"]
                    self.assertEqual(ids, [1, 1])
                    actual = logits_last(model, ids)
                    self.assertEqual(actual.device.type, device)
                    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
            download.assert_not_called()

    def test_composite_gemma_loads_identical_text_decoder_from_both_weight_layouts(self):
        config = Gemma3Config(
            text_config=dict(vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                             head_dim=8, num_attention_heads=2, num_key_value_heads=1,
                             layer_types=["sliding_attention", "full_attention"]),
            vision_config=dict(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                               num_attention_heads=2, image_size=8, patch_size=4),
            mm_tokens_per_image=4,
        )
        original = Gemma3ForConditionalGeneration(config).eval()
        expected = logits_last(original, [2, 4, 5])
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "test": 1}, unk_token="[UNK]")),
            unk_token="[UNK]",
        )
        for layout in ("sharded_legacy", "modern"):
            with self.subTest(layout=layout), TemporaryDirectory() as temp:
                folder = Path(temp)
                if layout == "sharded_legacy":
                    original.save_pretrained(folder, max_shard_size="8KB")
                else:
                    config.save_pretrained(folder)
                    weights = dict(original.state_dict())
                    del weights["lm_head.weight"]  # tied to embed_tokens
                    save_file(weights, folder / "model.safetensors")
                tokenizer.save_pretrained(folder)
                with patch.object(Gemma3ForConditionalGeneration, "__init__",
                                  side_effect=AssertionError("vision model loaded")):
                    text_model, loaded_tokenizer = load_model(folder, device="cpu")
                self.assertEqual(text_model.config.model_type, "gemma3_text")
                self.assertEqual(loaded_tokenizer("test")["input_ids"], [1])
                torch.testing.assert_close(logits_last(text_model, [2, 4, 5]), expected)

    @patch("huggingface_hub.snapshot_download")
    def test_hub_fetch_requires_opt_in_and_honors_revision(self, download):
        download.side_effect = LocalEntryNotFoundError("uncached revision")
        with self.assertRaisesRegex(FileNotFoundError, "--allow-download"):
            resolve_checkpoint("test/model", revision="abc123")
        self.assertTrue(download.call_args.kwargs["local_files_only"])
        self.assertEqual(download.call_args.kwargs["revision"], "abc123")
        download.side_effect = None
        download.return_value = "test-snapshot"
        self.assertEqual(resolve_checkpoint("test/model", revision="abc123", allow_download=True),
                         Path("test-snapshot"))
        self.assertFalse(download.call_args.kwargs["local_files_only"])
        self.assertEqual(download.call_args.kwargs["revision"], "abc123")

    def test_unavailable_device_fails_before_loading(self):
        with patch("torch.backends.mps.is_available", return_value=False), \
                patch("huggingface_hub.snapshot_download") as download:
            with self.assertRaisesRegex(RuntimeError, "MPS is unavailable"):
                load_model("test/model", device="mps", allow_download=True)
            download.assert_not_called()

@torch.inference_mode()
def logits_last(model, input_ids):
    ids = torch.as_tensor(input_ids)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    ids = ids.to(device=model.get_input_embeddings().weight.device, dtype=torch.long)
    return model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1].float().detach()

if __name__ == "__main__":
    unittest.main()
