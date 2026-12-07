import unittest
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuron_ripper.models.swiglu.rebuild import rebuild
from neuron_ripper.models.swiglu.surgery import compact_ffn, mask_ffn


class QwenSurgeryTest(unittest.TestCase):
    def setUp(self):
        config = Qwen2Config(
            vocab_size=49, hidden_size=24, intermediate_size=32,
            num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
            tie_word_embeddings=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.model = Qwen2ForCausalLM(config).cpu().eval()
        self.ids = torch.tensor([[7, 12, 35, 12, 5]])
        self.removed = {0: [2, 5], 1: [3, 7]}

    @torch.inference_mode()
    def logits(self, model):
        return model(self.ids).logits

    def test_rebuild_copies_every_weight_and_preserves_tying(self):
        original = self.model
        copy = rebuild(original)
        self.assertEqual(copy.state_dict().keys(), original.state_dict().keys())
        for name, param in original.named_parameters():
            cloned = copy.get_parameter(name)
            self.assertNotEqual(cloned.data_ptr(), param.data_ptr(), name)
            torch.testing.assert_close(cloned, param, atol=0, rtol=0)
        self.assertIs(copy.lm_head.weight, copy.model.embed_tokens.weight)
        expected = self.logits(original)
        torch.testing.assert_close(self.logits(copy), expected, atol=0, rtol=0)
        with torch.no_grad():
            copy.lm_head.weight.zero_()
        self.assertFalse(torch.equal(self.logits(copy), expected))
        torch.testing.assert_close(self.logits(original), expected, atol=0, rtol=0)

        # A configuration that disagrees with its weights must fail strict loading.
        original.config.intermediate_size += 1
        with self.assertRaises(RuntimeError):
            rebuild(original)

    def test_physical_slice_matches_scoped_mask_and_survives_reload(self):
        model = self.model
        baseline = self.logits(model)
        with self.assertRaisesRegex(RuntimeError, "leave mask"):
            with mask_ffn(model, self.removed):
                masked = self.logits(model)
                self.assertFalse(torch.equal(masked, baseline))
                raise RuntimeError("leave mask")
        torch.testing.assert_close(self.logits(model), baseline, atol=0, rtol=0)

        compact = compact_ffn(rebuild(model), self.removed)
        self.assertEqual(compact.config.intermediate_size, 30)
        self.assertIs(compact.lm_head.weight, compact.model.embed_tokens.weight)
        for i, block in enumerate(model.model.layers):
            kept = [j for j in range(32) if j not in self.removed[i]]
            mlp = compact.model.layers[i].mlp
            for name in ("gate_proj", "up_proj"):
                expected = getattr(block.mlp, name).weight[kept, :]
                torch.testing.assert_close(getattr(mlp, name).weight, expected, atol=0, rtol=0)
            torch.testing.assert_close(mlp.down_proj.weight, block.mlp.down_proj.weight[:, kept],
                                       atol=0, rtol=0)
        before = sum(p.numel() for p in model.parameters())
        after = sum(p.numel() for p in compact.parameters())
        self.assertEqual(before - after, 3 * 24 * 2 * 2)
        physical = self.logits(compact)
        torch.testing.assert_close(physical, masked, atol=1e-6, rtol=1e-5)
        with TemporaryDirectory() as save_dir:
            compact.save_pretrained(save_dir)
            reloaded = Qwen2ForCausalLM.from_pretrained(save_dir, local_files_only=True).eval()
            self.assertIs(reloaded.lm_head.weight, reloaded.model.embed_tokens.weight)
            torch.testing.assert_close(self.logits(reloaded), physical, atol=0, rtol=0)

    def test_invalid_removals_leave_the_model_intact(self):
        baseline = self.logits(self.model)
        parameters = dict(self.model.named_parameters())
        for removals in ({1: [32]}, {1: [2, 2]}, {0: [2]}, {0: [2], 1: [True]}):
            with self.subTest(removals=removals):
                with self.assertRaises(ValueError):
                    compact_ffn(self.model, removals)
                self.assertEqual(self.model.config.intermediate_size, 32)
                for name, param in self.model.named_parameters():
                    self.assertIs(param, parameters[name])
                torch.testing.assert_close(self.logits(self.model), baseline, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
