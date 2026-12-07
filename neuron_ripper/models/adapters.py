"""Resolve a model's decoder and FFN access for structural analysis and interventions."""

from collections.abc import Callable
from typing import Protocol

from neuron_ripper.models.registry import validate_supported_model
from neuron_ripper.models.swiglu.adapter import GatedMLPAdapter

__all__ = ("ModelAdapter", "adapter_for", "register_adapter")


class ModelAdapter(Protocol):
    """Contract for architecture-specific access to decoder blocks and FFN projections."""

    model: object
    decoder: object
    ffns: tuple
    down_projections: tuple

    def mask_channels(self, removals): ...


_ADAPTER_FACTORIES: dict[str, Callable[[object], ModelAdapter]] = {
    "swiglu": GatedMLPAdapter,
    "geglu": GatedMLPAdapter,
}


def register_adapter(ffn_style: str, factory: Callable[[object], ModelAdapter]) -> None:
    """Register or override an adapter factory for a given FFN style."""
    if not ffn_style:
        raise ValueError("ffn_style must be non-empty")
    _ADAPTER_FACTORIES[ffn_style] = factory


def adapter_for(model) -> ModelAdapter:
    """Return a compatible adapter for a supported causal language model."""
    spec = validate_supported_model(model)
    factory = _ADAPTER_FACTORIES.get(spec.ffn_style)
    if factory is None:
        supported = ", ".join(sorted(_ADAPTER_FACTORIES)) or "<none>"
        raise ValueError(
            f"No adapter registered for ffn_style={spec.ffn_style!r}. "
            f"Registered styles: {supported}"
        )
    return factory(model)
