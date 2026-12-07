"""Runnable experiments and their domain-specific reports."""

import argparse

from neuron_ripper.models.registry import MODEL_EXAMPLES


class ModelHelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Keep each example checkpoint ID on its own line after the argument defaults."""


MODEL_HELP = "Example model IDs:\n  " + "\n  ".join(MODEL_EXAMPLES)
