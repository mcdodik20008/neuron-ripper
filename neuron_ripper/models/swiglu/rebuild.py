"""Describe and reassemble a dense Hugging Face gated-MLP causal language model."""

from copy import deepcopy

import torch
from transformers import AutoModelForCausalLM

from neuron_ripper.models.registry import validate_supported_model

__all__ = ("architecture_report", "rebuild")


def architecture_report(model):
    """Return JSON-compatible dimensions. Linear weight shapes are [out, in]."""
    validate_supported_model(model)
    config = model.config
    embedding = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    layers = model.model.layers
    head_dim = getattr(
        layers[0].self_attn,
        "head_dim",
        config.hidden_size // config.num_attention_heads,
    )

    report = {
        "architecture": type(model).__name__,
        "model_type": config.model_type,
        "num_hidden_layers": len(layers),
        "hidden_size": embedding.shape[1],
        "vocab_size": embedding.shape[0],
        "intermediate_size": config.intermediate_size,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": head_dim,
        "embed_tokens": list(embedding.shape),
        "lm_head": list(head.shape),
        "final_norm": list(model.model.norm.weight.shape),
        "dtype": str(embedding.dtype),
        "device": str(embedding.device),
        "tied_embeddings": embedding is head,
        "unique_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "ffn_activation": getattr(config, "hidden_act", None),
        "residual_sequence": [
            "h1 = h0 + self_attn(input_layernorm(h0))",
            "x = post_attention_layernorm(h1)",
            "h2 = h1 + down_proj(act(gate_proj(x)) * up_proj(x))",
        ],
    }
    if hasattr(layers[0], "pre_feedforward_layernorm"):
        report["ffn_activation"] = config.hidden_activation
        report["residual_sequence"] = [
            "h1 = h0 + post_attention_layernorm(self_attn(input_layernorm(h0)))",
            "x = pre_feedforward_layernorm(h1)",
            "h2 = h1 + post_feedforward_layernorm(down_proj(act(gate_proj(x)) * up_proj(x)))",
        ]

    shapes = [_block_shapes(block) for block in layers]
    if all(shape == shapes[0] for shape in shapes):
        report["block_shapes"] = shapes[0]
    else:
        report["per_layer_shapes"] = shapes
    return report


def rebuild(model):
    """Construct a fresh model of the same architecture and load independent copies of its weights."""
    validate_supported_model(model)
    config = deepcopy(model.config)

    # Construct the module tree without allocating randomly initialized weights.
    with torch.device("meta"):
        fresh = AutoModelForCausalLM.from_config(config)

    # keep_vars exposes tied parameters as the same object to deepcopy. assign
    # retains each copied tensor's dtype and device when replacing meta tensors.
    weights = deepcopy(model.state_dict(keep_vars=True))
    fresh.load_state_dict(weights, strict=True, assign=True)
    for name, parameter in model.named_parameters():
        fresh.get_parameter(name).requires_grad_(parameter.requires_grad)

    # RoPE caches (including the local RoPE in Gemma 3) and Gemma's embedding
    # scale are non-persistent, so load_state_dict leaves them on meta.
    for name in ("rotary_emb", "rotary_emb_local"):
        if hasattr(model.model, name):
            setattr(fresh.model, name, deepcopy(getattr(model.model, name), {id(model.config): config}))
    embedding = model.get_input_embeddings()
    if hasattr(embedding, "embed_scale"):
        fresh.get_input_embeddings().embed_scale = embedding.embed_scale.clone()
    fresh.generation_config = deepcopy(model.generation_config)
    fresh.train(model.training)
    return fresh


def _block_shapes(block) -> dict:
    return {
        "input_layernorm": list(block.input_layernorm.weight.shape),
        "attention": {
            name: list(getattr(block.self_attn, name).weight.shape)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
            if hasattr(block.self_attn, name)
        },
        **{
            name: list(getattr(block, name).weight.shape)
            for name in ("post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
            if hasattr(block, name)
        },
        "mlp": {
            name: list(getattr(block.mlp, name).weight.shape)
            for name in ("gate_proj", "up_proj", "down_proj")
        },
    }
