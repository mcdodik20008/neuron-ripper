import unittest

import numpy as np

from neuron_ripper.datasets.mixed_calibration import DOMAINS, SAMPLES_PER_DOMAIN, TOKENS_PER_SAMPLE, load_mixed_calibration
from neuron_ripper.experiments.paper_controls.channels import LAYERS, REMOVE, published_mask
from neuron_ripper.experiments.paper_controls.results import verify_mixed


class MixedCalibrationTest(unittest.TestCase):
    def test_dataset_integrity_and_domain_balance(self):
        rows, manifest = load_mixed_calibration()
        self.assertEqual(len(rows), 128)
        self.assertEqual(manifest["total_tokens"], 10240)
        for domain in DOMAINS:
            domain_rows = [r for r in rows if r["domain"] == domain]
            self.assertEqual(len(domain_rows), SAMPLES_PER_DOMAIN)
            self.assertTrue(all(r["token_count"] == TOKENS_PER_SAMPLE for r in domain_rows))
        audit = manifest["contamination_audit"]
        self.assertEqual(audit["exact_substring_matches"], 0)
        self.assertEqual(audit["long_line_matches_ge50_chars"], 0)
        self.assertEqual(audit["ten_line_shingle_matches"], 0)

    def test_published_mask_shape_and_uniqueness(self):
        mask = published_mask("mixed")
        self.assertEqual(mask.shape, (LAYERS, REMOVE))
        for row in mask:
            self.assertEqual(np.unique(row).size, REMOVE)

    def test_verify_mixed_passes(self):
        verify_mixed()
