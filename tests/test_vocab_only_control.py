import unittest

from neuron_ripper.experiments.paper_controls.channels import LAYERS, VOCAB_REMOVE, mask_digest, published_mask
from neuron_ripper.experiments.paper_controls.inputs import compact_parameter_count
from neuron_ripper.experiments.paper_controls.results import verify_vocab
from neuron_ripper.experiments.paper_controls.runner import calibration_hash, pruning_rule


class VocabOnlyControlTest(unittest.TestCase):
    def test_vocab_mask_and_parameter_count(self):
        self.assertEqual(pruning_rule("matched_vocab"), ("vocab", VOCAB_REMOVE))
        self.assertEqual(compact_parameter_count(VOCAB_REMOVE), 7_234_852_352)
        mask = published_mask("vocab", VOCAB_REMOVE)
        self.assertEqual(mask.shape, (LAYERS, 0))
        self.assertEqual(mask_digest("vocab", VOCAB_REMOVE), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        self.assertEqual(calibration_hash("matched_vocab"), calibration_hash("matched_compute"))

    def test_verify_vocab_passes(self):
        verify_vocab()
