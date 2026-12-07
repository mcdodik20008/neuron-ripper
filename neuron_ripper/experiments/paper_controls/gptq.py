"""Quantize one BF16 Qwen2.5-7B using pretokenized calibration, then reopen the saved INT4."""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from . import gptq_memory


VERSIONS = {"torch": "2.5.1+cu121", "gptqmodel": "2.2.0", "transformers": "4.51.3", "triton": "3.1.0"}


def calibration_rows(data, vocab_size):
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 128:
        raise ValueError(f"Expected 128 GPTQ passages, found {len(rows)}")
    for i, row in enumerate(rows):
        ids = row["input_ids"]
        if (not ids or row["attention_mask"] != [1] * len(ids)
                or any(type(token) is not int or not 0 <= token < vocab_size for token in ids)):
            raise ValueError(f"Invalid IDs or attention mask for calibration passage {i}")
    return rows


def check_prepared_batches(expected):
    from gptqmodel.models.base import BaseGPTQModel

    prepare = BaseGPTQModel.prepare_dataset

    def checked(self, calibration_dataset, calibration_dataset_concat_size=None, batch_size=1):
        if batch_size != 1 or calibration_dataset_concat_size is not None or calibration_dataset != expected:
            raise ValueError("Unexpected calibration preprocessing")
        batches = prepare(self, calibration_dataset, calibration_dataset_concat_size, batch_size)
        if len(batches) != len(expected):
            raise ValueError("GPTQ filtered calibration samples")
        for batch, row in zip(batches, expected):
            if any(batch[key].tolist() != [row[key]] for key in ("input_ids", "attention_mask")):
                raise ValueError("GPTQ changed calibration tokens or masks")
        return batches

    BaseGPTQModel.prepare_dataset = checked


def quantize_worker(source, data, stage):
    import torch
    from gptqmodel import BACKEND, GPTQModel, QuantizeConfig
    from gptqmodel.looper.gptq_processor import GPTQProcessor

    config = json.loads((source / "config.json").read_bytes())
    examples = calibration_rows(data, config["vocab_size"])
    torch.manual_seed(0)
    torch.set_num_threads(3)
    free, total = torch.cuda.mem_get_info()
    if free <= 192 * 2**20:
        raise RuntimeError("Insufficient free CUDA memory")
    torch.cuda.set_per_process_memory_fraction((free - 192 * 2**20) / total)
    names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    remaining = {(i, name) for i in range(config["num_hidden_layers"]) for name in names}
    log_row = GPTQProcessor.log_new_row

    def record(processor, stat):
        log_row(processor, stat)
        if (int(stat["samples"]) != len(examples) or float(stat["damp"]) != 0.1
                or not math.isfinite(float(stat["loss"]))):
            raise ValueError(f"Invalid calibration for {stat['module']}")
        remaining.remove((int(stat["layer"]), stat["module"]))

    GPTQProcessor.log_new_row = record
    check_prepared_batches(examples)
    with tempfile.TemporaryDirectory(prefix="qwen-gptq-") as scratch:
        working = Path(scratch) / "fp16"
        working.mkdir()
        gptq_memory.prepare_fp16(source, working)
        gptq_memory.install(scratch)
        qc = QuantizeConfig(bits=4, group_size=128, sym=True, desc_act=False,
                            damp_percent=0.1, damp_auto_increment=0, true_sequential=True,
                            lm_head=False, format="gptq", parallel_packing=False,
                            pack_dtype=torch.int32, device="cuda")
        start = time.monotonic()
        model = GPTQModel.load(str(working), quantize_config=qc, torch_dtype=torch.float16,
                               local_files_only=True, trust_remote_code=False, attn_implementation="sdpa")
        model.quantize(examples, batch_size=1, calibration_enable_gpu_cache=False, buffered_fwd=False,
                       auto_gc=True, backend=BACKEND.TORCH)
        if remaining:
            raise ValueError(f"GPTQ did not calibrate all projections: {sorted(remaining)}")
        model.save(str(stage), max_shard_size=None)
        gptq_memory.copy_tokenizer(source, stage)
        provenance = stage / "provenance"
        provenance.mkdir()
        log = stage / "quant_log.csv"
        if log.exists():
            log.rename(provenance / log.name)
        record = {"quantization_seconds": time.monotonic() - start, "gpu": torch.cuda.get_device_name(),
                  "quantization_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "quantized_projections": config["num_hidden_layers"] * len(names),
                  "calibration_samples": len(examples), "calibration_tokens": sum(len(e["input_ids"]) for e in examples)}
        (provenance / "receipt.json").write_text(json.dumps(record), encoding="utf-8")


def verify_reload(stage, vocab_size):
    import torch
    from gptqmodel import GPTQModel
    from transformers import AutoTokenizer

    free, total = torch.cuda.mem_get_info()
    weight_bytes = sum(p.stat().st_size for p in stage.glob("*.safetensors"))
    if free < weight_bytes + 384 * 2**20:
        raise RuntimeError(f"Only {free / 2**30:.2f} GiB free before reloading the saved model")
    torch.cuda.set_per_process_memory_fraction((free - 192 * 2**20) / total)
    torch.set_num_threads(2)
    model = GPTQModel.load(str(stage), device="cuda", backend="triton", torch_dtype=torch.float16,
                           attn_implementation="sdpa", trust_remote_code=False).model.eval()
    tokenizer = AutoTokenizer.from_pretrained(stage, local_files_only=True)
    inputs = tokenizer("def add(a, b):\n    return", add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=1, do_sample=False, num_beams=1,
                                pad_token_id=tokenizer.eos_token_id, return_dict_in_generate=True,
                                output_logits=True, output_scores=True)
    logits = result.logits[0]
    token = int(result.sequences[0, -1].item())
    if (result.sequences.shape != (1, inputs.input_ids.shape[1] + 1) or tuple(logits.shape) != (1, vocab_size)
            or not torch.isfinite(logits).all().item() or token != int(result.scores[0].argmax(dim=-1).item())):
        raise ValueError("Invalid next-token distribution after loading the saved GPTQ model")
    return {"finite_logits": True, "token_id": token, "logits_shape": list(logits.shape)}


def quantize(source, calibration, target):
    from filelock import FileLock
    from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256

    if os.name != "posix" or any(version(p) != expected for p, expected in VERSIONS.items()):
        raise RuntimeError(f"Use the pinned Linux worker ({VERSIONS})")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    source, target = source.resolve(strict=True), target.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Use separate source and output directories")
    target.parent.mkdir(parents=True, exist_ok=True)
    inputs = calibration.read_bytes()
    config = json.loads((source / "config.json").read_bytes())
    calibration_rows(inputs, config["vocab_size"])
    mask = source / "provenance/mask.json"
    identity = {"source_sha256": local_checkpoint_sha256(source),
                "pruning": json.loads(mask.read_bytes()) if mask.is_file() else None,
                "calibration_jsonl_sha256": hashlib.sha256(inputs).hexdigest(), "versions": VERSIONS}
    if mask.is_file():
        exported = (source / "provenance/source.sha256").read_text(encoding="ascii").strip()
        if identity["source_sha256"] != exported:
            raise ValueError(f"Exported BF16 weights changed after channel removal: {source}")
    receipt = Path("provenance/receipt.json")
    with FileLock(str(target) + ".lock", timeout=0):
        if target.exists():
            record = json.loads((target / receipt).read_bytes())
            if (any(record.get(k) != v for k, v in identity.items()) or not record["reload"]["finite_logits"]
                    or record["checkpoint_sha256"] != local_checkpoint_sha256(target)):
                raise ValueError(f"Existing checkpoint has different inputs or contents: {target}")
            return
        with tempfile.TemporaryDirectory(prefix=".gptq-", dir=target.parent) as temp:
            stage = Path(temp) / "checkpoint"
            stage.mkdir()
            # A fresh process releases the layer mappings and CUDA allocator before reload.
            worker = multiprocessing.get_context("spawn").Process(target=quantize_worker, args=(source, inputs, stage))
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"GPTQ worker exited with code {worker.exitcode}")
            reload = verify_reload(stage, config["vocab_size"])
            record = json.loads((stage / receipt).read_bytes())
            record.update(identity, reload=reload, checkpoint_sha256=local_checkpoint_sha256(stage),
                          weight_bytes=sum(p.stat().st_size for p in stage.glob("*.safetensors")))
            (stage / receipt).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local BF16 model and tokenizer directory")
    parser.add_argument("calibration", type=Path, help="128 JSONL rows with input_ids and attention_mask")
    parser.add_argument("output", type=Path, help="Destination for HF GPTQ INT4 weights")
    args = parser.parse_args()
    quantize(args.source, args.calibration, args.output)


if __name__ == "__main__":
    main()
