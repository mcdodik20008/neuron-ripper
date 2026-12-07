"""Measure FFN channel activations and select channels for per-layer pruning."""

from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from numbers import Integral

import torch

from neuron_ripper.models.adapters import adapter_for

__all__ = (
    "SpanRmsCriterion",
    "down_proj_col_norms",
    "select_uniform_masks",
    "validate_score_matrix",
)


@dataclass(frozen=True)
class SpanRmsCriterion:
    """Teacher-forced RMS on the same sequences, with a choice of measured positions."""

    name: str
    pairs: tuple[tuple[str, str], ...]
    span: str

    def __post_init__(self):
        if self.span not in {"full", "read", "compute"}:
            raise ValueError(f"Unknown calibration span: {self.span}")
        if not self.name or not self.pairs:
            raise ValueError("A span criterion needs a name and at least one pair")

    def _sequences(self, tokenizer):
        for prompt, solution in self.pairs:
            # Freeze the prefix exactly as it is supplied at inference. A BPE merge
            # across the boundary must not move any answer text into that prefix.
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            answer = tokenizer.encode(solution, add_special_tokens=False)
            if not prefix or not answer:
                raise ValueError("Each calibration pair needs prompt and solution tokens")
            yield prefix + answer, len(prefix) - 1

    def token_counts(self, tokenizer) -> dict[str, int]:
        total, read = 0, 0
        for ids, split in self._sequences(tokenizer):
            total += len(ids)
            read += split
        return {"full": total, "read": read, "compute": total - read}

    def measure(self, model, tokenizer) -> torch.Tensor:
        def intervals():
            for ids, split in self._sequences(tokenizer):
                start = split if self.span == "compute" else 0
                end = split if self.span == "read" else len(ids)
                yield ids, start, end

        return _collect_token_rms(model, intervals())


@torch.inference_mode()
def _collect_token_rms(model, intervals: Iterable[tuple[list[int], int, int]]) -> torch.Tensor:
    downs = adapter_for(model).down_projections
    if not downs:
        raise ValueError("model has no FFN down_projections")

    width = downs[0].in_features
    if any(proj.in_features != width for proj in downs):
        raise ValueError("all layers must share the same FFN intermediate_size")

    input_device = _model_input_device(model)
    sum_sq = [
        torch.zeros(
            width,
            dtype=torch.float32 if proj.weight.device.type == "mps" else torch.float64,
            device=proj.weight.device,
        )
        for proj in downs
    ]
    total_tokens = 0

    was_training = model.training
    model.eval()
    try:
        with ExitStack() as hooks:
            for layer_idx, proj in enumerate(downs):
                def capture(module, args, idx=layer_idx):
                    x = args[0][:, start:end, :].detach().float()
                    sum_sq[idx].add_(x.pow(2).sum(dim=(0, 1)).to(dtype=sum_sq[idx].dtype))

                hook = proj.register_forward_pre_hook(capture)
                hooks.callback(hook.remove)

            for ids, start, end in intervals:
                if start == end:
                    continue
                total_tokens += end - start
                inputs = torch.tensor([ids], dtype=torch.long, device=input_device)
                _forward_no_cache(model, inputs)
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Selected calibration span contains no token positions")
    stacked = torch.stack([acc.to(device="cpu", dtype=torch.float64) for acc in sum_sq], dim=0)
    return torch.sqrt(stacked / total_tokens).to(dtype=torch.float32)


def down_proj_col_norms(model) -> torch.Tensor:
    """Return [num_layers, intermediate_size] L2 norm of each down_proj input column."""
    downs = adapter_for(model).down_projections
    if not downs:
        raise ValueError("model has no FFN down_projections")
    norms = [proj.weight.detach().float().norm(dim=0).cpu() for proj in downs]
    return torch.stack(norms, dim=0)


def select_uniform_masks(
        scores: torch.Tensor,
        count_per_layer: int,
        *,
        largest: bool = False,
) -> dict[int, list[int]]:
    """Select count_per_layer channels independently in each layer (ties broken by channel ID)."""
    matrix = validate_score_matrix(scores, name="scores")
    num_layers, width = matrix.shape
    count = _validate_count(count_per_layer, name="count_per_layer", maximum=width)
    if count == 0:
        return {layer: [] for layer in range(num_layers)}

    order = torch.argsort(matrix, dim=1, descending=largest, stable=True)
    return {layer: sorted(order[layer, :count].tolist()) for layer in range(num_layers)}


def _validate_count(value: int, *, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}], got {value!r}")
    return int(value)


def validate_score_matrix(
        tensor: torch.Tensor,
        *,
        name: str,
        expected_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    matrix = torch.as_tensor(tensor).detach().to(device="cpu", dtype=torch.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D [num_layers, width] tensor")
    if expected_shape is not None and tuple(matrix.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(matrix.shape)} does not match expected {expected_shape}")
    if not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _model_input_device(model) -> torch.device:
    emb = model.get_input_embeddings()
    if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
        return emb.weight.device
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return torch.device(dev)
    return torch.device("cpu")


def _forward_no_cache(model, input_ids: torch.Tensor):
    try:
        return model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    except TypeError:
        return model(input_ids=input_ids, use_cache=False)
