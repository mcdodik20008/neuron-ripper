"""Public code benchmarks and their pinned comparison checkpoints."""

import json
from pathlib import Path

DEFAULT_VARIANTS = ("baseline", "vocab_only", "joint_1536_broad")
BASELINE_1_5B = "baseline_1_5b"
MBPP_JOINT = "joint_1536_mbpp_compute"
SUPPORTED_VARIANTS = (*DEFAULT_VARIANTS, BASELINE_1_5B, MBPP_JOINT)
MBPP_MODELS = {
    BASELINE_1_5B: "Исходная Qwen2.5-1.5B",
    "baseline": "Исходная Qwen2.5-3B",
    "vocab_only": "Словарь",
    "joint_1536_broad": "Словарь + MLP (broad)",
    MBPP_JOINT: "Словарь + MLP (MBPP train, compute)",
}
MBPP_SUFFIX = "_mbpp_calibrated"
PUBLIC_PAIR = ("baseline", MBPP_JOINT)
BASE_REVISION = "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
BASE_3B_SHA256 = "cf6ddc139f55c4f8a2bed7e0559b13fa21140a2ebeaddb3286d0785d8bb6448d"

BASE_1_5B_MODEL = "Qwen/Qwen2.5-1.5B"
BASE_1_5B_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BASE_1_5B_SHA256 = "5e76f7898ea90b1658a3104f3b9fbdc8e13645c591d1f39b78726c01c920509b"


def selected_comparison(variants):
    if len(variants) < 2 or len(set(variants)) != len(variants):
        raise ValueError("Select at least two distinct model variants")
    models = {key: label for key, label in MBPP_MODELS.items() if key in variants}
    if len(models) != len(variants):
        raise ValueError(f"Unknown model variant in {variants}")
    return models, "_" + "_vs_".join(models)


def verify_mbpp_checkpoint(checkpoint: Path, fingerprint: str) -> None:
    """Verify that the measured weights came from the requested calibration."""
    from neuron_ripper.datasets.mbpp import load_mbpp_calibration

    if not fingerprint or not (checkpoint / "config.json").is_file() or not any(checkpoint.glob("*.safetensors")):
        raise ValueError(f"{checkpoint}: expected the saved model weights and config.json")
    report_path = checkpoint.parent / "report.json"
    if not report_path.is_file():
        raise ValueError(f"{checkpoint}: expected the joint surgery report at {report_path}")
    report = json.loads(report_path.read_bytes())
    expected = {
        "joint_checkpoint_sha256": fingerprint, "local_checkpoint_sha256": BASE_3B_SHA256,
        "calibration": "mbpp-train", "ffn_count_per_layer": 1536, "reload_verified": True,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"{report_path}: expected {key}={value!r} for {MBPP_JOINT}")
    _, canonical = load_mbpp_calibration()
    corpus = report.get("calibration_corpus") or {}
    for key, value in {"span": "compute", "pairs_sha256": canonical["pairs_sha256"]}.items():
        if corpus.get(key) != value:
            raise ValueError(f"{report_path}: expected calibration_corpus.{key}={value!r}")
