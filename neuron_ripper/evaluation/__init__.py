"""Standard academic benchmark wrappers for neuron-ripper."""

from .lm_eval_bench import BENCHMARK_PRESETS, run_lm_eval

__all__ = ["BENCHMARK_PRESETS", "run_lm_eval"]