import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from neuron_ripper.methods import language_channels as channels


class FixtureTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        # A joint encoding can merge the boundary. The deployed prompt still ends in token 2.
        return {"ab": [1, 2], "c": [3], "abc": [1, 9], "d": [4], "": []}[text]


class FixtureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down = torch.nn.Linear(1, 1, bias=False)

    def get_input_embeddings(self):
        return self.down

    def forward(self, input_ids, **kwargs):
        # The observed activations depend on the prompt, even for a solution-only position.
        return self.down(input_ids.cumsum(dim=1).float().unsqueeze(-1))


class SpanRmsTest(unittest.TestCase):
    def setUp(self):
        self.model = FixtureModel()
        self.tokenizer = FixtureTokenizer()
        self.enterContext(patch.object(channels, "adapter_for",
                                       return_value=SimpleNamespace(down_projections=[self.model.down])))

    def test_counts_and_activations_use_causal_boundary(self):
        pairs = (("ab", "c"), ("c", "d"))
        # Per example the full activations are [1, 3, 6] and [3, 7].
        for span, values in {"read": [1], "compute": [3, 6, 3, 7], "full": [1, 3, 6, 3, 7]}.items():
            with self.subTest(span=span):
                criterion = channels.SpanRmsCriterion("python", pairs, span)
                self.assertEqual(criterion.token_counts(self.tokenizer), {"read": 1, "compute": 4, "full": 5})
                actual = criterion.measure(self.model, self.tokenizer)
                expected = torch.tensor(values, dtype=torch.float32).square().mean().sqrt().reshape(1, 1)
                torch.testing.assert_close(actual, expected)
                self.assertTrue(self.model.training)
                self.assertFalse(self.model.down._forward_pre_hooks)

    def test_invalid_or_empty_span_fails_cleanly(self):
        for pairs, span in [((("", "c"),), "compute"), ((("c", ""),), "full"), ((("c", "d"),), "read")]:
            with self.subTest(pairs=pairs, span=span), self.assertRaises(ValueError):
                channels.SpanRmsCriterion("python", pairs, span).measure(self.model, self.tokenizer)
            self.assertTrue(self.model.training)
            self.assertFalse(self.model.down._forward_pre_hooks)
