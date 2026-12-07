import unittest

import torch

from neuron_ripper.experiments.paper_controls.channels import ChannelVariance, wifv_removals


class WifvTest(unittest.TestCase):
    def test_pooled_variance_matches_centered_solution_positions(self):
        x = torch.tensor([[2, 8, 1], [4, 8, 3], [11, 8, 7]], dtype=torch.bfloat16)
        weight = torch.tensor([[1, 2, 3], [-2, 1, 1]], dtype=torch.bfloat16)
        moments = ChannelVariance(3, "cpu")
        # Split into unequal spans, one with zero within-span variance.
        moments.add(x[:1])
        moments.add(x[1:])
        expected = x.double().var(dim=0, correction=1) * weight.double().square().sum(dim=0)
        torch.testing.assert_close(moments.score(weight, 3), expected)
        with self.assertRaises(ValueError):
            moments.score(weight, 2)

    def test_selection_retains_fp64_precision_and_breaks_ties_by_channel_id(self):
        scores = torch.tensor([[1 + 1e-10, 1., 1., 3.]], dtype=torch.float64)
        self.assertEqual(wifv_removals(scores, 1).tolist(), [[1]])
        self.assertEqual(wifv_removals(scores, 2).tolist(), [[1, 2]])
