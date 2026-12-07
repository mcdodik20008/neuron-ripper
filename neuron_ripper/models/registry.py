"""Dense text decoders supported by structural FFN surgery."""

from dataclasses import dataclass
from pathlib import Path

__all__ = (
    "MODEL_EXAMPLES",
    "ModelSourceChoices",
    "SUPPORTED_MODELS",
    "ModelSpec",
    "validate_model_config",
    "validate_supported_model",
)


MODEL_EXAMPLES = (
    "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B",
    "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base",
    "meta-llama/Llama-3.1-8B", "google/gemma-2b", "google/gemma-2-9b", "google/gemma-3-12b-pt",
)


class ModelSourceChoices:
    """Offer known checkpoints in argparse and accept local exports or other Hub IDs."""

    def __init__(self, *, labeled=False):
        self.labeled = labeled

    def __iter__(self):
        return (f"baseline={source}" if self.labeled else source for source in MODEL_EXAMPLES)

    def __contains__(self, value):
        if self.labeled:
            label, separator, value = value.partition("=")
            if not label or not separator:
                return False
        if not value:
            return False
        if value in MODEL_EXAMPLES or Path(value).expanduser().is_dir():
            return True
        from huggingface_hub.utils import HFValidationError, validate_repo_id
        try:
            validate_repo_id(value)
        except HFValidationError:
            return False
        return True


@dataclass(frozen=True)
class ModelSpec:
    model_type: str
    family: str
    ffn_style: str = "swiglu"


SUPPORTED_MODELS: dict[str, ModelSpec] = {
    "qwen2": ModelSpec(model_type="qwen2", family="Qwen2"),
    "qwen3": ModelSpec(model_type="qwen3", family="Qwen3"),
    "llama": ModelSpec(model_type="llama", family="Llama"),
    "gemma": ModelSpec(model_type="gemma", family="Gemma", ffn_style="geglu"),
    "gemma2": ModelSpec(model_type="gemma2", family="Gemma 2", ffn_style="geglu"),
    "gemma3_text": ModelSpec(model_type="gemma3_text", family="Gemma 3 Text", ffn_style="geglu"),
}


def validate_model_config(config) -> ModelSpec:
    """Validate a Hugging Face config against SUPPORTED_MODELS."""
    model_type = getattr(config, "model_type", None)
    spec = SUPPORTED_MODELS.get(model_type)
    if spec is None:
        supported = ", ".join(sorted(SUPPORTED_MODELS))
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Supported architectures: {supported}"
        )
    return spec


def validate_supported_model(model) -> ModelSpec:
    """Validate that a loaded causal LM matches the supported decoder contract."""
    config = getattr(model, "config", None)
    if config is None:
        raise TypeError(
            f"Expected a Hugging Face causal LM with .config, got {type(model).__name__}"
        )
    spec = validate_model_config(config)
    _validate_decoder_layers(model)
    return spec


def _validate_decoder_layers(model) -> None:
    decoder = getattr(model, "model", None)
    layers = getattr(decoder, "layers", None)
    if decoder is None or not layers:
        raise TypeError(
            f"Expected {type(model).__name__} to expose non-empty .model.layers"
        )
