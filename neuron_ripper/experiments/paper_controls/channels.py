"""Original FFN channel IDs, seeded controls and BF16 profiling on a single GPU."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REFS = ROOT / "references/qwen2.5-7b"
CHANNELS = REFS / "channel-selection"
NORM = REFS / "weight-norm"
BUDGET = REFS / "pruning-budget"
WIFV = REFS / "wifv"
MIXED = REFS / "mixed-cal"
VOCAB = REFS / "vocab-only"
RULES = ("compute", "full", "random0", "random1", "random2")
LAYERS, WIDTH, REMOVE = 28, 18944, 1920
BUDGET_REMOVE = 3840
VOCAB_REMOVE = 0


def published_mask(rule, count=REMOVE):
    if rule == "vocab" and count == VOCAB_REMOVE:
        return np.zeros((LAYERS, 0), dtype="<u4")
    if rule in ("compute", "full", "norm", "wifv", "mixed"):
        directory = BUDGET if count == BUDGET_REMOVE else (NORM if rule == "norm" else CHANNELS)
        if rule == "wifv":
            directory = WIFV
        elif rule == "mixed":
            directory = MIXED
        with np.load(directory / "masks.npz", allow_pickle=False) as archive:
            bits = np.unpackbits(archive[rule], axis=1, bitorder="little")
        if bits.shape != (LAYERS, WIDTH):
            raise ValueError(f"{rule}: incorrect mask dimensions")
        rows = [np.flatnonzero(row) for row in bits]
    else:
        protocol = json.loads((CHANNELS / "report.json").read_bytes())["pruning"]
        seed = protocol["compared_masks"][rule]["seed"]
        rng = random.Random(seed)
        rows = [sorted(rng.sample(range(WIDTH), REMOVE)) for _ in range(LAYERS)]
    removed = np.asarray(rows, dtype="<u4")
    expected = mask_digest(rule, count)
    if removed.shape != (LAYERS, count) or hashlib.sha256(removed.tobytes()).hexdigest() != expected:
        raise ValueError(f"{rule}: original channel IDs differ from the published checksum")
    return removed


def mask_digest(rule, count=REMOVE):
    if rule == "vocab" and count == VOCAB_REMOVE:
        return hashlib.sha256(b"").hexdigest()
    if count == BUDGET_REMOVE:
        return json.loads((BUDGET / "mask.json").read_bytes())["variants"][rule]["sorted_removals_sha256"]
    if count != REMOVE:
        raise ValueError(f"Unknown pruning budget: {count}")
    if rule in ("norm", "wifv", "mixed"):
        directory = NORM if rule == "norm" else (WIFV if rule == "wifv" else MIXED)
        return json.loads((directory / "mask.json").read_bytes())["sorted_removals_sha256"]
    protocol = json.loads((CHANNELS / "report.json").read_bytes())["pruning"]
    if rule == "compute":
        return protocol["historical_compute_mask_sha256"]
    return protocol["compared_masks"][rule]["sorted_removals_sha256"]


def weight_norm_mask(source, count=REMOVE):
    """Rank the full BF16 model's down-projection columns on CPU, without activations."""
    import torch
    from safetensors import safe_open

    weight_map = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    rows = []
    with torch.inference_mode():
        for layer in range(LAYERS):
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            with safe_open(source / weight_map[key], framework="pt", device="cpu") as shard:
                weights = shard.get_tensor(key)
                if weights.dtype != torch.bfloat16 or weights.shape != (3584, WIDTH):
                    raise ValueError(f"{key}: unexpected source tensor")
                norms = torch.linalg.vector_norm(weights, ord=2, dim=0, dtype=torch.float32)
                if not torch.isfinite(norms).all():
                    raise ValueError(f"{key}: nonfinite channel norm")
                # Stable sorting breaks equal scores by ascending original channel ID.
                rows.append(torch.argsort(norms, stable=True)[:count].sort().values.numpy())
    return np.asarray(rows, dtype="<u4")


class ChannelVariance:
    """Pool centered second moments across variable-length solution spans in FP64."""

    def __init__(self, width, device):
        import torch

        self.n = 0
        self.mean = torch.zeros(width, dtype=torch.float64, device=device)
        self.m2 = torch.zeros_like(self.mean)

    def add(self, values):
        import torch

        rows = values.reshape(-1, self.mean.numel())
        size = len(rows)
        variance, mean = torch.var_mean(rows.double(), dim=0, correction=0)
        total = self.n + size
        delta = mean - self.mean
        self.m2.add_(variance * size + delta.square() * (self.n * size / total))
        self.mean.add_(delta * (size / total))
        self.n = total

    def score(self, weights, positions):
        if self.n != positions or positions < 2:
            raise ValueError(f"Expected {positions} solution positions, saw {self.n}")
        # Bound the transient GPU allocation while summing each original BF16 column's squares.
        norm2 = self.mean.new_zeros(self.mean.shape)
        for rows in weights.split(128):
            norm2.add_(rows.double().square_().sum(dim=0))
        return (norm2 * (self.m2 / (self.n - 1))).cpu()


def wifv_removals(matrix, count):
    import torch

    if matrix.dtype != torch.float64 or not torch.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("WIFV scores must be finite nonnegative FP64 values")
    order = torch.argsort(matrix, dim=1, stable=True)
    return order[:, :count].sort(dim=1).values.numpy().astype("<u4")


def profile(source, tokenizer_dir, output, count=REMOVE, *, wifv=False):
    """Recalculate compute and full on compact-vocabulary inputs, one BF16 layer at a time."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    from neuron_ripper.datasets.mbpp import load_mbpp_calibration
    from neuron_ripper.methods.language_channels import SpanRmsCriterion, select_uniform_masks
    from neuron_ripper.methods.vocab_pruning import plan_from_checkpoint_dir

    weight_map = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]

    def tensor(key):
        with safe_open(source / weight_map[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key)

    config = AutoConfig.from_pretrained(source, local_files_only=True)
    config._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    pairs, metadata = load_mbpp_calibration()
    criterion = SpanRmsCriterion(name="python_full", pairs=pairs, span="full")
    counts = criterion.token_counts(tokenizer)
    pruning = json.loads((CHANNELS / "report.json").read_bytes())["pruning"]
    if counts != pruning["mbpp_profile_positions"] or metadata["pairs_sha256"] != pruning["mbpp_train_pairs_sha256"]:
        raise ValueError("MBPP pairs or tokenization differ from the original profile")
    device = torch.device("cuda")
    id_map = torch.tensor(plan_from_checkpoint_dir(source).kept_old_ids)
    scores = {"compute": []} if count == BUDGET_REMOVE or wifv else {"full": [], "compute": []}
    fluctuations = []
    with torch.inference_mode():
        rotary = Qwen2RotaryEmbedding(config, device=device).to(torch.bfloat16)
        embeddings = tensor("model.embed_tokens.weight")
        states, cutoffs, positions, cos_sin, masks = [], [], [], [], []
        for ids, split in criterion._sequences(tokenizer):
            state = embeddings[id_map[ids]].unsqueeze(0).to(device)
            pos = torch.arange(len(ids), device=device).unsqueeze(0)
            states.append(state)
            cutoffs.append(split)
            positions.append(pos)
            cos_sin.append(rotary(state, pos))
            masks.append(create_causal_mask(config=config, input_embeds=state, attention_mask=None,
                                            cache_position=pos[0], past_key_values=None, position_ids=pos))
        del embeddings
        for idx in range(LAYERS):
            prefix = f"model.layers.{idx}."
            with torch.device("meta"):
                block = Qwen2DecoderLayer(config=config, layer_idx=idx)
            block.load_state_dict({k[len(prefix):]: tensor(k).to(device) for k in weight_map if k.startswith(prefix)},
                                  strict=True, assign=True)
            block.eval()
            sums = {rule: torch.zeros(WIDTH, dtype=torch.float64, device=device) for rule in scores}
            moments = ChannelVariance(WIDTH, device) if wifv else None

            def capture(_, args):
                values = args[0].detach()
                for rule in sums:
                    start = split if rule == "compute" else 0
                    sums[rule].add_(values[:, start:, :].float().square().sum(dim=(0, 1)).double())
                if moments is not None:
                    moments.add(values[:, split:, :])

            hook = block.mlp.down_proj.register_forward_pre_hook(capture)
            for i, split in enumerate(cutoffs):
                states[i] = block(states[i], attention_mask=masks[i], position_ids=positions[i],
                                  position_embeddings=cos_sin[i], cache_position=positions[i][0], use_cache=False)
            hook.remove()
            norms = block.mlp.down_proj.weight.float().norm(dim=0).cpu()
            for rule in scores:
                scores[rule].append((sums[rule].cpu() / counts[rule]).sqrt().float() * norms)
            if wifv:
                fluctuations.append(moments.score(block.mlp.down_proj.weight, counts["compute"]))
                print(f"WIFV profile: layer {idx + 1}/{LAYERS}", flush=True)
            del block, sums
    local = {}
    for rule, layers in scores.items():
        matrix = torch.stack(layers)
        if count == BUDGET_REMOVE or wifv:
            np.save(output / f"{rule}-impact.npy", matrix.numpy(), allow_pickle=False)
        ids = np.asarray(list(select_uniform_masks(matrix, count).values()), dtype="<u4")
        replacements = sum(np.setdiff1d(a, b).size for a, b in zip(published_mask(rule, count), ids))
        local[rule] = ids
        print(f"{rule}: {replacements} replaced original channel IDs out of {ids.size}")
    if wifv:
        matrix = torch.stack(fluctuations)
        np.save(output / "wifv-impact.npy", matrix.numpy(), allow_pickle=False)
        local["wifv"] = wifv_removals(matrix, count)
        if (WIFV / "mask.json").is_file() and not np.array_equal(local["wifv"], published_mask("wifv", count)):
            raise ValueError("WIFV selected different channel IDs from the published mask")
    filename = "reprofiled-masks.npz" if count == REMOVE else f"reprofiled-masks-{count}.npz"
    np.savez_compressed(output / filename, **local)


def profile_mixed(source, tokenizer_dir, output, count=REMOVE):
    """Profile FFN channel RMS activations on the 4-domain non-MBPP corpus on a single GPU."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    from neuron_ripper.datasets.mixed_calibration import TOTAL_TOKENS, load_mixed_calibration
    from neuron_ripper.methods.language_channels import select_uniform_masks
    from neuron_ripper.methods.vocab_pruning import plan_from_checkpoint_dir

    weight_map = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]

    def tensor(key):
        with safe_open(source / weight_map[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key)

    config = AutoConfig.from_pretrained(source, local_files_only=True)
    config._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    rows, _ = load_mixed_calibration()
    sequences = []
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(ids) != row["token_count"]:
            raise ValueError(f"{row['id']}: tokenized length {len(ids)} != {row['token_count']}")
        sequences.append(ids)
    total_tokens = sum(len(seq) for seq in sequences)
    if total_tokens != TOTAL_TOKENS:
        raise ValueError(f"Expected {TOTAL_TOKENS} tokens, got {total_tokens}")

    device = torch.device("cuda")
    id_map = torch.tensor(plan_from_checkpoint_dir(source).kept_old_ids)
    layer_scores = []
    with torch.inference_mode():
        rotary = Qwen2RotaryEmbedding(config, device=device).to(torch.bfloat16)
        embeddings = tensor("model.embed_tokens.weight")
        states, positions, cos_sin, masks = [], [], [], []
        for ids in sequences:
            state = embeddings[id_map[ids]].unsqueeze(0).to(device)
            pos = torch.arange(len(ids), device=device).unsqueeze(0)
            states.append(state)
            positions.append(pos)
            cos_sin.append(rotary(state, pos))
            masks.append(create_causal_mask(config=config, input_embeds=state, attention_mask=None,
                                            cache_position=pos[0], past_key_values=None, position_ids=pos))
        del embeddings
        for idx in range(LAYERS):
            prefix = f"model.layers.{idx}."
            with torch.device("meta"):
                block = Qwen2DecoderLayer(config=config, layer_idx=idx)
            block.load_state_dict({k[len(prefix):]: tensor(k).to(device) for k in weight_map if k.startswith(prefix)},
                                  strict=True, assign=True)
            block.eval()
            sums = torch.zeros(WIDTH, dtype=torch.float64, device=device)

            def capture(_, args):
                values = args[0].detach()
                sums.add_(values.float().square().sum(dim=(0, 1)).double())

            hook = block.mlp.down_proj.register_forward_pre_hook(capture)
            for i in range(len(states)):
                states[i] = block(states[i], attention_mask=masks[i], position_ids=positions[i],
                                  position_embeddings=cos_sin[i], cache_position=positions[i][0], use_cache=False)
            hook.remove()
            norms = block.mlp.down_proj.weight.float().norm(dim=0).cpu()
            layer_scores.append((sums.cpu() / total_tokens).sqrt().float() * norms)
            print(f"Mixed profile: layer {idx + 1}/{LAYERS}", flush=True)
            del block, sums

    matrix = torch.stack(layer_scores)
    np.save(output / "mixed-impact.npy", matrix.numpy(), allow_pickle=False)
    ids = np.asarray(list(select_uniform_masks(matrix, count).values()), dtype="<u4")
    if (MIXED / "mask.json").is_file() and not np.array_equal(ids, published_mask("mixed", count)):
        raise ValueError("Mixed-domain calibration selected different channel IDs from the published mask")
    filename = "reprofiled-masks.npz" if count == REMOVE else f"reprofiled-masks-{count}.npz"
    np.savez_compressed(output / filename, mixed=ids)
