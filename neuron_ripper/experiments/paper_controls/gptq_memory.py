"""File-backed FP16 weights and single-tensor writes for GPTQModel 2.2.0 on Linux."""
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "added_tokens.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json",
)


def copy_tokenizer(source, target):
    for name in TOKENIZER_FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
        else:
            (target / name).unlink(missing_ok=True)


def write_header(stream, header):
    encoded = json.dumps(header, separators=(",", ":")).encode()
    padded = encoded + b" " * (-len(encoded) % 8)
    stream.write(struct.pack("<Q", len(padded)))
    stream.write(padded)


def convert_shard(source, target):
    import numpy as np

    with source.open("rb") as reader, target.open("xb") as writer:
        length = struct.unpack("<Q", reader.read(8))[0]
        if not 0 < length < 64 * 2**20:
            raise ValueError(f"Invalid safetensors header in {source}")
        header = json.loads(reader.read(length))
        for key, desc in header.items():
            if key != "__metadata__":
                if desc["dtype"] != "BF16":
                    raise ValueError(f"Expected BF16 in {source.name}: {key}")
                desc["dtype"] = "F16"
        write_header(writer, header)
        while raw := reader.read(4 * 2**20):
            bits = np.frombuffer(raw, dtype="<u2").astype("<u4")
            values = (bits << 16).view("<f4").astype("<f2")
            if not np.isfinite(values).all():
                raise ValueError(f"{source.name} contains weights outside FP16 range")
            writer.write(values.tobytes())


def prepare_fp16(source, target):
    config = json.loads((source / "config.json").read_bytes())
    if config["model_type"] != "qwen2" or config["tie_word_embeddings"]:
        raise ValueError("This worker supports Qwen2 with an untied output head")
    config["dtype"] = config["torch_dtype"] = "float16"
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    copy_tokenizer(source, target)
    index = source / "model.safetensors.index.json"
    if index.exists():
        shutil.copyfile(index, target / index.name)
    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No safetensors found in {source}")
    for shard in shards:
        convert_shard(shard, target / shard.name)


def load_mapped(source, **kwargs):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    if kwargs.get("torch_dtype") != torch.float16 or kwargs.get("device_map") != {"": "cpu"}:
        raise ValueError("Expected initial CPU placement of FP16 weights")
    source = Path(source)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16, attn_implementation="sdpa")
    pending = dict(model.named_parameters())
    for shard in sorted(source.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                param = pending.pop(name)
                tensor = file.get_tensor(name)
                if tensor.dtype != torch.float16 or tensor.shape != param.shape:
                    raise ValueError(f"Bad shape or dtype for {name}")
                parent, attr = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), attr, torch.nn.Parameter(tensor, requires_grad=False))
    if pending:
        raise ValueError(f"Missing weights: {sorted(pending)}")
    if (source / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(source, local_files_only=True)
    return model.eval()


def exact_inverse(self, L, upper=False, block_size=None):
    import torch

    try:
        return torch.cholesky_inverse(L, upper=upper)
    except torch.cuda.OutOfMemoryError:
        if not L.is_cuda:
            raise
    torch.cuda.empty_cache()
    print(f"Solving full {L.shape[0]}-wide Cholesky inverse on CPU", flush=True)
    return torch.cholesky_inverse(L.cpu(), upper=upper).to(L.device)


class SingleTensorWrite:
    """Defer GPTQModel's clone().contiguous() until its tensor is written."""
    def __init__(self, tensor):
        self.tensor = tensor

    def clone(self):
        return self

    def contiguous(self):
        return self


def save_stream(tensors, filename, metadata):
    import torch

    if sys.byteorder != "little":
        raise ValueError("Expected a little-endian GPTQ worker")
    # safetensors serializes the integer block first, then FP16, lexically within dtype.
    dtypes = {torch.int32: "I32", torch.float16: "F16"}
    order = sorted(tensors, key=lambda key: (tensors[key].tensor.dtype != torch.int32, key))
    header = {"__metadata__": metadata}
    offset = 0
    for key in order:
        tensor = tensors[key].tensor
        if tensor.device.type != "cpu":
            raise ValueError(f"Expected {key} on the CPU for serialization")
        end = offset + tensor.numel() * tensor.element_size()
        header[key] = dict(dtype=dtypes[tensor.dtype], shape=list(tensor.shape), data_offsets=[offset, end])
        offset = end
    with open(filename, "wb") as file:
        write_header(file, header)
        for key in order:
            tensors[key].tensor.detach().contiguous().numpy().tofile(file)


def install(scratch):
    import torch
    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.models import writer
    from gptqmodel.models.definitions.qwen2 import Qwen2GPTQ
    from gptqmodel.quantization.gptq import GPTQ

    finalize = GPTQProcessor.submodule_finalize
    get_state = writer.get_state_dict_for_save

    def map_finished_module(processor, module):
        finalize(processor, module)
        if processor.stream:
            torch.cuda.synchronize()
        # A private Linux mapping survives unlink and can be reclaimed under RAM pressure.
        tensor = module.weight.detach()
        if tensor.device.type != "cpu" or tensor.dtype != torch.float16:
            raise ValueError("GPTQ produced an unexpected tensor for spill")
        with tempfile.NamedTemporaryFile(dir=scratch) as file:
            tensor.contiguous().numpy().tofile(file)
            file.flush()
            mapped = torch.from_file(file.name, shared=False, size=tensor.numel(), dtype=tensor.dtype)
            module.weight.data = mapped.view(tensor.shape)

    class LocalLoader(Qwen2GPTQ.loader):
        from_pretrained = staticmethod(load_mapped)

    Qwen2GPTQ.loader = LocalLoader
    GPTQProcessor.submodule_finalize = map_finished_module
    GPTQ.block_cholesky_inverse = exact_inverse
    writer.get_state_dict_for_save = lambda model: {
        key: SingleTensorWrite(value) for key, value in get_state(model).items()
    }
    writer.safe_save = save_stream
