"""Load a supported causal LM checkpoint on CPU, CUDA, or Apple MPS."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from neuron_ripper.models.checkpoints import local_checkpoint_sha256, resolve_checkpoint
from neuron_ripper.models.registry import validate_model_config

__all__ = ("PRECISIONS", "load_model")

# Float32 by default makes small ablation effects easier to resolve.
PRECISIONS = {
    "auto": torch.float32,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def load_model(
    source,
    device="auto",
    dtype="auto",
    *,
    revision=None,
    allow_download=False,
    expected_sha256: str | None = None,
):
    """Load a supported causal LM and tokenizer from a local directory or Hub repo."""
    if dtype not in PRECISIONS:
        raise ValueError(f"dtype must be one of {', '.join(PRECISIONS)}")

    target = _resolve_device(device)
    directory = Path(
        resolve_checkpoint(source, revision=revision, allow_download=allow_download)
    )

    if expected_sha256 is not None:
        actual_sha256 = local_checkpoint_sha256(directory)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Checkpoint SHA256 mismatch for {source!s}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )

    config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    composite_gemma = config.model_type == "gemma3"
    if composite_gemma:
        # Instantiate only the text decoder from 4B/12B/27B multimodal checkpoints.
        config = config.get_text_config()
    validate_model_config(config)

    # Keep Qwen's pre-tokenization regex when reopening a Transformers 4.57 export.
    tokenizer = AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        fix_mistral_regex=False,
    )

    # Keep the native checkpoint dtype in config for lossless export of selected
    # rows, even when measurements use a wider compute dtype.
    model, loading = AutoModelForCausalLM.from_pretrained(
        directory,
        config=config,
        local_files_only=True,
        dtype="auto",
        output_loading_info=True,
        # Transformers strips the legacy language_model prefix itself.
        key_mapping={r"^model\.language_model\.": "model."} if composite_gemma else None,
    )
    if composite_gemma and loading["missing_keys"]:
        raise ValueError(f"Incomplete Gemma 3 text checkpoint: missing {loading['missing_keys']}")
    return model.to(device=target, dtype=PRECISIONS[dtype]).eval(), tokenizer


def _resolve_device(device) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this PyTorch environment. Select --device cpu or auto."
        )
    if target.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is unavailable in this PyTorch environment. Select --device cpu or auto."
        )
    return target
