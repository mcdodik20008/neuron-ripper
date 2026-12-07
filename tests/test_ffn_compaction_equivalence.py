"""Verify numerical equivalence of mask_ffn, physical compact_ffn, and save/reload."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import pytest
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from neuron_ripper.models.adapters import adapter_for
from neuron_ripper.models.swiglu.rebuild import architecture_report, rebuild
from neuron_ripper.models.swiglu.surgery import compact_ffn, mask_ffn


def _tiny_qwen2(tie_word_embeddings: bool = True) -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return model


@torch.inference_mode()
def test_mask_compact_and_reload_logits_match(tmp_path: Path) -> None:
    base_model = _tiny_qwen2(tie_word_embeddings=True)
    input_ids = torch.tensor([[1, 7, 42, 13, 99, 5]], dtype=torch.long)

    # Разные каналы в разных слоях, но одинаковая остаточная ширина (128 - 32 = 96)
    removals = {
        0: list(range(0, 32)),
        1: list(range(10, 42)),
    }

    # 1. Временная маска
    with mask_ffn(base_model, removals):
        masked_logits = base_model(input_ids=input_ids, use_cache=False).logits.clone()

    # Убеждаемся, что после выхода из контекста не осталось висящих хуков
    for module in base_model.modules():
        assert len(module._forward_hooks) == 0
        assert len(module._forward_pre_hooks) == 0

    # 2. Физическое сжатие на копии модели
    compacted = compact_ffn(deepcopy(base_model), removals)
    assert compacted.config.intermediate_size == 96
    for layer in compacted.model.layers:
        assert layer.mlp.gate_proj.weight.shape == (96, 64)
        assert layer.mlp.up_proj.weight.shape == (96, 64)
        assert layer.mlp.down_proj.weight.shape == (64, 96)

    compacted_logits = compacted(input_ids=input_ids, use_cache=False).logits
    max_diff_mask = (masked_logits - compacted_logits).abs().max().item()
    assert max_diff_mask < 1e-5, f"mask_ffn vs compact_ffn diff too high: {max_diff_mask}"

    # 3. Сохранение на диск и чистая перезагрузка
    save_dir = tmp_path / "compacted_ckpt"
    compacted.save_pretrained(save_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(save_dir, dtype=torch.float32).eval()

    assert reloaded.config.intermediate_size == 96
    assert reloaded.get_input_embeddings().weight.data_ptr() == reloaded.get_output_embeddings().weight.data_ptr()

    reloaded_logits = reloaded(input_ids=input_ids, use_cache=False).logits
    max_diff_reload = (compacted_logits - reloaded_logits).abs().max().item()
    assert max_diff_reload == 0.0, f"compact_ffn vs reloaded diff: {max_diff_reload}"


@pytest.mark.parametrize("model_type", ["llama", "qwen3", "gemma", "gemma2", "gemma3_text"])
@torch.inference_mode()
def test_dense_text_backbones(model_type, tmp_path):
    kwargs = dict(
        vocab_size=64, hidden_size=24, intermediate_size=32, head_dim=8,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    if model_type == "gemma3_text":
        kwargs["layer_types"] = ["sliding_attention", "full_attention"]
    config = AutoConfig.for_model(model_type, **kwargs)
    model = AutoModelForCausalLM.from_config(config).cpu().eval()
    ids = torch.tensor([[1, 5, 12, 9]])
    remove = {0: [1, 3], 1: [2, 4]}

    report = architecture_report(model)
    assert report["model_type"] == model_type
    assert report["ffn_activation"] == ("gelu_pytorch_tanh" if model_type.startswith("gemma") else "silu")
    adapter = adapter_for(model)
    assert adapter.down_projections == tuple(block.mlp.down_proj for block in model.model.layers)
    with adapter.mask_channels(remove):
        expected = model(ids, use_cache=False).logits

    compact = compact_ffn(rebuild(model), remove)
    actual = compact(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert compact.config.intermediate_size == 30
    assert model.config.intermediate_size == 32
    compact.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
    torch.testing.assert_close(loaded(ids, use_cache=False).logits, actual, rtol=0, atol=0)
