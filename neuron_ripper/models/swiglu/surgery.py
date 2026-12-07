"""Channel ablations and physical compaction of dense, gated FFNs."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from numbers import Integral

import torch
from torch import nn

from neuron_ripper.models.registry import validate_supported_model

__all__ = ("compact_ffn", "mask_ffn")


@contextmanager
def mask_ffn(model, removals: Mapping[int, Sequence[int]]):
    """Temporarily zero selected channel activations immediately before down_proj."""
    removed = _validate_removals(model, removals)
    with ExitStack() as hooks:
        for block, channels in zip(model.model.layers, removed):
            if not channels:
                continue
            down = block.mlp.down_proj
            indices = torch.tensor(sorted(channels), dtype=torch.long, device=down.weight.device)

            def mask_input(module, args, indices=indices):
                return (args[0].index_fill(-1, indices, 0), *args[1:])

            hook = down.register_forward_pre_hook(mask_input)
            hooks.callback(hook.remove)
        yield model


def compact_ffn(model, removals: Mapping[int, Sequence[int]]):
    """Physically narrow all FFNs in place and return the save_pretrained-ready model.

    Each layer must retain the same positive width. The channels may differ by
    layer. An absent layer has no removals, and an empty mapping is an identity.
    """
    removed = _validate_removals(model, removals)
    width = model.config.intermediate_size
    remaining_widths = {width - len(channels) for channels in removed}
    if len(remaining_widths) != 1 or 0 in remaining_widths:
        raise ValueError("All layers must retain the same positive intermediate_size")
    new_width = remaining_widths.pop()
    if new_width == width:
        return model

    # Prepare every parameter before mutating the model. Validation or allocation
    # failures leave the original model usable.
    replacements = []
    for block, channels in zip(model.model.layers, removed):
        mlp = block.mlp
        kept = torch.tensor(
            [index for index in range(width) if index not in channels],
            dtype=torch.long,
            device=mlp.down_proj.weight.device,
        )
        for proj, axis in ((mlp.gate_proj, 0), (mlp.up_proj, 0), (mlp.down_proj, 1)):
            weight = _select_parameter(proj.weight, axis, kept)
            bias = proj.bias
            if axis == 0 and bias is not None:
                bias = _select_parameter(bias, 0, kept)
            replacements.append((proj, weight, bias))

    for proj, weight, bias in replacements:
        proj.weight = weight
        proj.bias = bias
        proj.out_features, proj.in_features = weight.shape

    for block in model.model.layers:
        if hasattr(block.mlp, "intermediate_size"):
            block.mlp.intermediate_size = new_width
    model.config.intermediate_size = new_width
    return model


def _validate_removals(model, removals) -> list[set[int]]:
    validate_supported_model(model)
    if not isinstance(removals, Mapping):
        raise TypeError("removals must map layer numbers to channel indices")

    layers = model.model.layers
    width = model.config.intermediate_size
    removed: list[set[int]] = [set() for _ in layers]
    for layer, channels in removals.items():
        if (
            isinstance(layer, bool)
            or not isinstance(layer, Integral)
            or not 0 <= layer < len(layers)
        ):
            raise ValueError(f"Invalid FFN layer index: {layer!r}")
        for channel in channels:
            if (
                isinstance(channel, bool)
                or not isinstance(channel, Integral)
                or not 0 <= channel < width
            ):
                raise ValueError(f"Invalid FFN channel {channel!r} for layer {layer}")
            if channel in removed[layer]:
                raise ValueError(f"Duplicate FFN channel {channel} for layer {layer}")
            removed[layer].add(int(channel))

    for i, block in enumerate(layers):
        mlp = block.mlp
        channel_counts = (
            mlp.gate_proj.out_features,
            mlp.up_proj.out_features,
            mlp.down_proj.in_features,
        )
        if channel_counts != (width, width, width):
            raise ValueError(f"FFN width in layer {i} disagrees with model.config")
    return removed


def _select_parameter(parameter: nn.Parameter, axis: int, indices: torch.Tensor) -> nn.Parameter:
    values = parameter.detach().index_select(axis, indices.to(parameter.device))
    return nn.Parameter(values, requires_grad=parameter.requires_grad)
