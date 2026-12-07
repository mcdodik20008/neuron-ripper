"""Physical vocabulary compaction and checkpoint export for causal language models."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import torch
from torch import nn

from neuron_ripper.methods.vocab_pruning import VocabPlan
from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256
from neuron_ripper.models.registry import validate_supported_model

__all__ = ("compact_vocab", "save_pruned_checkpoint", "write_pruned_tokenizer")


def compact_vocab(model, plan: VocabPlan):
    """Physically shrink embed_tokens (and lm_head) in place according to VocabPlan.

    Preserves weight tying (embedding is head) so architecture_report and rebuild
    behave identically to the original dense model.
    """
    validate_supported_model(model)

    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if emb is None or head is None:
        raise ValueError("Model must expose both input and output embeddings")

    vocab_size = emb.weight.shape[0]
    if not plan.kept_old_ids:
        raise ValueError("VocabPlan must keep at least one token")
    if max(plan.kept_old_ids) >= vocab_size or min(plan.kept_old_ids) < 0:
        raise ValueError("VocabPlan contains token ids outside model.config.vocab_size")
    if plan.padded_vocab_size < plan.real_vocab_size:
        raise ValueError("padded_vocab_size cannot be smaller than real_vocab_size")

    tied = emb.weight is head.weight
    indices = torch.tensor(plan.kept_old_ids, dtype=torch.long)

    # Prepare all new parameters and remapped config fields before mutating the model.
    new_emb_weight = _slice_and_pad_parameter(emb.weight, indices, plan.padded_vocab_size)
    new_head_weight = (
        new_emb_weight
        if tied
        else _slice_and_pad_parameter(head.weight, indices, plan.padded_vocab_size)
    )
    new_head_bias = None
    if getattr(head, "bias", None) is not None:
        padded_bias = _slice_and_pad_parameter(
            head.bias.unsqueeze(1), indices, plan.padded_vocab_size
        )
        new_head_bias = nn.Parameter(
            padded_bias.detach().squeeze(1), requires_grad=head.bias.requires_grad
        )

    remapped_cfg = {
        attr: _remap_special_id(getattr(model.config, attr), plan.old_to_new_id)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id")
        if hasattr(model.config, attr)
    }
    remapped_gen = {
        attr: _remap_special_id(getattr(model.generation_config, attr), plan.old_to_new_id)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id")
        if hasattr(model.generation_config, attr)
    }
    new_padding_idx = _remap_special_id(emb.padding_idx, plan.old_to_new_id)

    # Commit mutations atomically.
    emb.weight = new_emb_weight
    emb.num_embeddings = plan.padded_vocab_size
    emb.padding_idx = new_padding_idx

    head.weight = new_head_weight
    if new_head_bias is not None:
        head.bias = new_head_bias
    if hasattr(head, "out_features"):
        head.out_features = plan.padded_vocab_size

    model.config.vocab_size = plan.padded_vocab_size
    if hasattr(model, "vocab_size"):
        model.vocab_size = plan.padded_vocab_size
    if hasattr(model.model, "vocab_size"):
        model.model.vocab_size = plan.padded_vocab_size
    if hasattr(model.model, "padding_idx"):
        model.model.padding_idx = new_padding_idx

    for attr, val in remapped_cfg.items():
        setattr(model.config, attr, val)
    for attr, val in remapped_gen.items():
        setattr(model.generation_config, attr, val)

    return model


def write_pruned_tokenizer(
    source_dir: Path | str,
    target_dir: Path | str,
    plan: VocabPlan,
) -> None:
    """Write synchronized tokenizer.json, vocab.json, merges.txt, and tokenizer_config.json."""
    src = Path(source_dir)
    tok_path = src / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {src}")

    dst = Path(target_dir)
    dst.mkdir(parents=True, exist_ok=True)

    tok_json = deepcopy(json.loads(tok_path.read_text(encoding="utf-8")))
    tok_json["model"]["vocab"] = plan.new_vocab
    tok_json["model"]["merges"] = plan.new_merges
    tok_json["added_tokens"] = plan.new_added_tokens
    (dst / "tokenizer.json").write_text(
        json.dumps(tok_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Keep legacy vocab.json and merges.txt in sync with tokenizer.json.
    (dst / "vocab.json").write_text(
        json.dumps(plan.new_vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    merges_lines = ["#version: 0.2"]
    for m in plan.new_merges:
        merges_lines.append(f"{m[0]} {m[1]}" if plan.merges_are_lists else m)
    (dst / "merges.txt").write_text("\n".join(merges_lines) + "\n", encoding="utf-8")

    tok_cfg_path = src / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if "added_tokens_decoder" in tok_cfg:
            tok_cfg["added_tokens_decoder"] = {
                str(plan.old_to_new_id[int(k)]): v
                for k, v in tok_cfg["added_tokens_decoder"].items()
                if int(k) in plan.old_to_new_id
            }
        (dst / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    for extra in ("special_tokens_map.json", "chat_template.jinja"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)


def save_pruned_checkpoint(
    model,
    source_checkpoint_dir: Path | str,
    plan: VocabPlan,
    output_dir: Path | str,
) -> str:
    """Save the pruned model and tokenizer files and return local_checkpoint_sha256."""
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    write_pruned_tokenizer(source_checkpoint_dir, dst, plan)
    return local_checkpoint_sha256(dst)


def _slice_and_pad_parameter(
    parameter: nn.Parameter,
    indices: torch.Tensor,
    padded_size: int,
) -> nn.Parameter:
    selected = parameter.detach().index_select(0, indices.to(parameter.device))
    if padded_size > selected.shape[0]:
        pad = torch.zeros(
            (padded_size - selected.shape[0], selected.shape[1]),
            dtype=selected.dtype,
            device=selected.device,
        )
        selected = torch.cat((selected, pad), dim=0)
    return nn.Parameter(selected, requires_grad=parameter.requires_grad)


def _remap_special_id(value, old_to_new_id: dict[int, int]):
    if value is None:
        return None
    if isinstance(value, list):
        return [old_to_new_id[v] for v in value if v in old_to_new_id]
    if value not in old_to_new_id:
        raise ValueError(f"Special token id {value!r} was pruned from the vocabulary")
    return old_to_new_id[value]