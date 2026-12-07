import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuron_ripper.methods.vocab_pruning import build_vocab_plan
from neuron_ripper.models.swiglu.rebuild import architecture_report, rebuild
from neuron_ripper.models.swiglu.vocab_surgery import compact_vocab


def _tiny_qwen(vocab_size=32, tie_word_embeddings=True):
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=None,
        eos_token_id=vocab_size - 1,
        pad_token_id=vocab_size - 1,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model


def test_bpe_ancestor_closure_keeps_intermediate_cyrillic_bytes():
    # "а" in UTF-8 is 0xD0 0xB0 -> in GPT-2 byte-to-unicode: "Ð" (0xD0), "°" (0xB0).
    # "б" in UTF-8 is 0xD0 0xB1 -> "Ð", "±".
    # "中" in UTF-8 is 0xE4 0xB8 0xAD -> "ä", "¸", "Ń" (3 bytes, must be pruned).
    tok_json = {
        "model": {
            "vocab": {
                "a": 0,
                "Ð": 1,   # 0xD0 (1 byte)
                "°": 2,   # 0xB0 (1 byte)
                "±": 3,   # 0xB1 (1 byte)
                "ä": 4,   # 0xE4 (1 byte)
                "¸": 5,   # 0xB8 (1 byte)
                "Ń": 6,   # 0xAD (1 byte)
                "Ð°": 7,  # "а" (keep)
                "Ð°Ð": 8, # broken 1.5 Cyrillic letters (ancestor of "аб" -> MUST be kept!)
                "Ð°Ð±": 9,# "аб" (keep)
                "ä¸": 10, # broken CJK prefix (must be pruned)
                "ä¸Ń": 11,# "中" (must be pruned)
            },
            "merges": [
                "Ð °",
                "Ð° Ð",
                "Ð°Ð ±",
                "ä ¸",
                "ä¸ Ń",
            ],
        },
        "added_tokens": [{"id": 15, "content": "<|endoftext|>", "special": True}],
    }
    plan = build_vocab_plan(tok_json, pad_to_multiple=8)

    assert "Ð°Ð±" in plan.new_vocab
    assert "Ð°Ð" in plan.new_vocab  # Pulled in by ancestor closure!
    assert "ä¸" not in plan.new_vocab
    assert "ä¸Ń" not in plan.new_vocab
    assert plan.padded_vocab_size == 16  # 11 kept tokens -> padded to multiple of 8
    assert plan.old_to_new_id[15] == 10


def test_compact_vocab_preserves_logits_tying_and_rebuild():
    torch.manual_seed(42)
    model = _tiny_qwen(vocab_size=32, tie_word_embeddings=True)
    orig = rebuild(model)

    tok_json = {
        "model": {
            "vocab": {"a": 0, "b": 1, "c": 2, "ab": 5},
            "merges": ["a b"],
        },
        "added_tokens": [{"id": 31, "content": "<|endoftext|>", "special": True}],
    }
    plan = build_vocab_plan(tok_json, pad_to_multiple=8)
    compact_vocab(model, plan)

    report = architecture_report(model)
    assert report["vocab_size"] == 8
    assert report["tied_embeddings"] is True
    assert model.config.eos_token_id == plan.old_to_new_id[31]

    # Logits on kept tokens must match bit-for-bit before softmax.
    old_input = torch.tensor([[0, 5, 1]])
    new_input = torch.tensor([[plan.old_to_new_id[i] for i in (0, 5, 1)]])
    with torch.inference_mode():
        old_logits = orig(input_ids=old_input).logits[0, -1]
        new_logits = model(input_ids=new_input).logits[0, -1]

    kept_idx = torch.tensor(plan.kept_old_ids, dtype=torch.long)
    assert torch.allclose(old_logits[kept_idx], new_logits[: plan.real_vocab_size], atol=1e-6)

    # Ensure rebuild() still works cleanly on the compacted model.
    cloned = rebuild(model)
    assert architecture_report(cloned)["vocab_size"] == 8
    assert architecture_report(cloned)["tied_embeddings"] is True