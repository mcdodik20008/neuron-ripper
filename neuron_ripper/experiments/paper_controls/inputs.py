"""Rebuild the vocabulary, calibration windows and structurally pruned BF16 weights."""
import hashlib
import json
import random
import re
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

from .channels import BUDGET_REMOVE, CHANNELS, LAYERS, REFS, REMOVE, VOCAB_REMOVE, WIDTH, published_mask

BASE_REV = "d149729398750b98c0af14eb82c78cfe92750796"
BASE_FILES = ("config.json", "generation_config.json", "merges.txt", "tokenizer_config.json", "tokenizer.json",
              "vocab.json", "model.safetensors.index.json", "model-*-of-*.safetensors")


def source_model(directory):
    from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256
    if directory is None:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download("Qwen/Qwen2.5-7B", revision=BASE_REV, allow_patterns=list(BASE_FILES)))
    directory = Path(directory).resolve(strict=True)
    if local_checkpoint_sha256(directory) != json.loads((CHANNELS / "report.json").read_bytes())["pruning"]["parent_checkpoint_sha256"]:
        raise ValueError(f"{directory}: expected the BF16 Qwen2.5-7B Base snapshot {BASE_REV}")
    return directory


def write_vocab(source, destination, count=REMOVE):
    from neuron_ripper.methods.vocab_pruning import plan_from_checkpoint_dir
    from neuron_ripper.models.swiglu.vocab_surgery import write_pruned_tokenizer
    from transformers import AutoConfig, GenerationConfig

    plan = plan_from_checkpoint_dir(source)
    write_pruned_tokenizer(source, destination, plan)
    # Git and the archived Ubuntu run store UTF-8 LF, including on Windows hosts.
    for path in destination.iterdir():
        if path.suffix in (".json", ".txt") and path.is_file():
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    generation = GenerationConfig.from_pretrained(source, local_files_only=True)
    for obj in (cfg, generation):
        for field in ("eos_token_id", "bos_token_id", "pad_token_id"):
            token = getattr(obj, field, None)
            if token is not None:
                setattr(obj, field, plan.old_to_new_id[token])
    cfg.vocab_size = plan.padded_vocab_size
    cfg.intermediate_size = WIDTH - count
    cfg.save_pretrained(destination)
    generation.save_pretrained(destination)
    return plan


def _continuous_windows(tokenizer, corpus, cal):
    # A boundary before an ASCII space followed by a letter is a Qwen pre-tokenizer split.
    # Chunking bounds peak CPU memory. The complete JSONL digest is verified before use.
    ids = array("I")
    boundary = re.compile(r"(?<=[A-Za-z])(?= [A-Za-z])")
    start = 0
    while start < len(corpus):
        match = boundary.search(corpus, start + 65536)
        stop = match.start() if match else len(corpus)
        ids.extend(tokenizer.encode(corpus[start:stop], add_special_tokens=False).ids)
        start = stop
    rng = random.Random(cal["seed"])
    for _ in range(cal["num_samples"]):
        pos = rng.randint(0, len(ids) - 2048 - 1)
        yield list(ids[pos:pos + 2048])


def calibration(source, output, parquet=None):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    cal = json.loads((REFS / "matched-gptq/report.json").read_bytes())["calibration"]
    if parquet is None:
        from huggingface_hub import hf_hub_download
        parquet = Path(hf_hub_download(cal["dataset"], f"{cal['config']}/train-00000-of-00001.parquet",
                                      repo_type="dataset", revision=cal["dataset_revision"]))
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != cal["dataset_sha256"]:
        raise ValueError("WikiText parquet differs from the published train split")
    corpus = cal["corpus_join"].join(pq.read_table(parquet, columns=["text"])["text"].to_pylist())
    if hashlib.sha256(corpus.encode()).hexdigest() != cal["corpus_utf8_sha256"]:
        raise ValueError("Joined WikiText corpus differs from the paper")
    output.mkdir(parents=True, exist_ok=True)
    write_vocab(source, output / "tokenizer")
    directory = output / "calibration"
    directory.mkdir(exist_ok=True)
    texts = [corpus[start:stop] for start, stop in cal["char_start_end_exclusive"]]
    archive = json.loads((CHANNELS / "report.json").read_bytes())["variants"]["compute"]
    for key, path in (("matched_base", source / "tokenizer.json"),
                      ("matched_compute", output / "tokenizer/tokenizer.json"),
                      ("channel", output / "tokenizer/tokenizer.json")):
        variant = "base" if key == "matched_base" else "compute"
        manifest = cal["variants"][variant]
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["tokenizer_sha256"]:
            raise ValueError(f"{variant}: unexpected tokenizer")
        tok = Tokenizer.from_file(str(path))
        tok.no_padding()
        tok.no_truncation()
        if key == "channel":
            rows = _continuous_windows(tok, corpus, cal)
            expected = archive["calibration_input_jsonl_sha256"]
        else:
            rows = (tok.encode(text, add_special_tokens=False).ids for text in texts)
            expected = manifest["input_ids_jsonl_sha256"]
        payload = b"".join((json.dumps({"input_ids": ids, "attention_mask": [1] * len(ids)},
                                       separators=(",", ":")) + "\n").encode() for ids in rows)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{key}: ordered GPTQ inputs differ from the paper")
        temp = directory / (key + ".tmp")
        temp.write_bytes(payload)
        temp.replace(directory / (key + ".jsonl"))


def mask_provenance(rule, count=REMOVE):
    record = {"revision": BASE_REV, "rule": rule, "removed_sha256": hashlib.sha256(published_mask(rule, count).tobytes()).hexdigest()}
    if count != REMOVE:
        record["removed_per_layer"] = count
    return record


def bf16_directory(output, rule, count):
    return output / "bf16" / (rule if count == REMOVE else f"{rule}-{count}")


def compact_parameter_count(count):
    return 6_656_824_832 - (count - REMOVE) * LAYERS * 3 * 3584


def export(source, output, rule, count=REMOVE):
    """Write BF16 tensors preserving the original values and channel order, with bounded host memory."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256

    if count not in (REMOVE, BUDGET_REMOVE, VOCAB_REMOVE) or (count == BUDGET_REMOVE and rule not in ("norm", "compute")) or (count == VOCAB_REMOVE and rule != "vocab"):
        raise ValueError(f"Unknown rule and budget: {rule}, {count}")
    removed = published_mask(rule, count)
    target = bf16_directory(output, rule, count)
    target.parent.mkdir(parents=True, exist_ok=True)
    key_map = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    provenance = mask_provenance(rule, count)
    if target.exists():
        receipt = target / "provenance/mask.json"
        fingerprint = target / "provenance/source.sha256"
        if (receipt.is_file() and json.loads(receipt.read_bytes()) == provenance and fingerprint.is_file()
                and fingerprint.read_text().strip() == local_checkpoint_sha256(target)):
            return target
        raise FileExistsError(f"Incomplete or unrelated checkpoint at {target}")
    with TemporaryDirectory(dir=target.parent, prefix=rule + "-") as tmp:
        stage = Path(tmp) / "checkpoint"
        plan = write_vocab(source, stage, count)
        vocab = torch.tensor(plan.kept_old_ids)
        keep = []
        for row in removed:
            bits = torch.ones(WIDTH, dtype=torch.bool)
            bits[torch.tensor(row.astype("int64"))] = False
            keep.append(bits.nonzero().flatten())
        shards = {}
        pending = {}
        size = 0
        total_size = 0
        shard_count = 0

        def flush():
            nonlocal size, shard_count
            shard_count += 1
            filename = f"model-{shard_count:05d}.safetensors"
            save_file(pending, stage / filename, metadata={"format": "pt"})
            shards.update(dict.fromkeys(pending, filename))
            pending.clear()
            size = 0

        for filename in sorted(set(key_map.values())):
            with safe_open(source / filename, framework="pt", device="cpu") as shard:
                for key in sorted(shard.keys()):
                    tensor = shard.get_tensor(key)
                    if key in ("model.embed_tokens.weight", "lm_head.weight"):
                        rows = tensor.index_select(0, vocab)
                        pad = plan.padded_vocab_size - rows.shape[0]
                        tensor = torch.nn.functional.pad(rows, (0, 0, 0, pad))
                        del rows
                    elif ".mlp." in key and count > 0:
                        layer = int(key.split(".")[2])
                        axis = 1 if ".down_proj." in key else 0
                        tensor = tensor.index_select(axis, keep[layer])
                    nbytes = tensor.numel() * tensor.element_size()
                    if pending and size + nbytes > 1_000_000_000:
                        flush()
                    pending[key] = tensor
                    size += nbytes
                    total_size += nbytes
        if pending:
            flush()
        if set(shards) != set(key_map) or total_size != 2 * compact_parameter_count(count):
            raise ValueError("Unexpected tensor set or parameter count in BF16 export")
        (stage / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": shards}), encoding="utf-8")
        (stage / "provenance").mkdir()
        (stage / "provenance/mask.json").write_text(json.dumps(provenance), encoding="utf-8")
        (stage / "provenance/source.sha256").write_text(local_checkpoint_sha256(stage) + "\n", encoding="ascii")
        stage.rename(target)
    return target
