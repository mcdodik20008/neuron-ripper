"""Generate or resume one greedy base-model completion per code benchmark task."""

import gc
import hashlib
import json
import time

import torch
import transformers
from filelock import FileLock
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from neuron_ripper.models.checkpoints import local_checkpoint_sha256, resolve_checkpoint
from neuron_ripper.storage import PROJECT_ROOT

from . import humaneval_xl
from . import (
    BASELINE_1_5B, BASE_1_5B_MODEL, BASE_1_5B_REVISION, BASE_1_5B_SHA256, BASE_3B_SHA256, BASE_REVISION,
    MBPP_JOINT, verify_mbpp_checkpoint,
)

DEFAULT_RUN = PROJECT_ROOT / "runs/code-bench-3b"
SURGERY = PROJECT_ROOT / "runs/Qwen/Qwen2.5-3B"
# The original run predates per-series manifests. Identify its files by content on resume.
ORIGINAL_MODELS = {
    "baseline": BASE_3B_SHA256,
    "vocab_only": "29af89ae7a1844d2de7042e80a2c28a8fed88a229faeca9c4c8b1e5776f42e82",
    "joint_1536_broad": "b74e547aa3cb9d375a91e530074886f55caca029b1fa83b9ce6b7e5b36a8cd6d",
}
ORIGINAL_PROMPTS = {
    "humaneval_plus": "52393a98c30316d32577c2ca6b5b346bea2a9ba3e38aad566fedccaf1e5c0414",
    "mbpp_plus": "e6e30f7945c6e959749a06fd8d9b2e6052ea7d75198a27d26eb1ef645dc0e7e4",
    "cruxeval_o": "bfaf27756e1c275db28b978e03e0c6be7f5411999936ad02dd82293d50d54c93",
}
BASE_STOPS = ("<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint(")
PYTHON_FUNCTION = (768, BASE_STOPS + ("\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "))
XL_TASKS = humaneval_xl.TASKS
TASKS = {
    "humaneval_plus": PYTHON_FUNCTION,
    "mbpp_plus": (768, BASE_STOPS + ('\n"""', "\nassert")),
    "cruxeval_o": (1024, ("[/ANSWER]",)),
    **dict.fromkeys(XL_TASKS, PYTHON_FUNCTION),
}


def json_lines(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def cut_at_stop(raw, stops):
    matches = [raw.index(stop) for stop in stops if stop in raw]
    return raw[:min(matches)] if matches else raw


class TextStop(StoppingCriteria):
    """Scan only generated text. Check in small intervals, then cut at the first marker."""

    def __init__(self, tokenizer, start, stops):
        self.tokenizer = tokenizer
        self.start = start
        self.stops = stops

    def __call__(self, input_ids, scores, **kwargs):
        added = input_ids.shape[1] - self.start
        if added % 8:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        tails = input_ids[:, max(self.start, input_ids.shape[1] - 48):].tolist()
        texts = self.tokenizer.batch_decode(tails, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return torch.tensor([any(stop in text for stop in self.stops) for text in texts], device=input_ids.device)


@torch.inference_mode()
def generate_batch(model, tokenizer, items, task):
    limit, stops = TASKS[task]
    batch = tokenizer([item["prompt"] for item in items], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
    start = batch.input_ids.shape[1]
    output = model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                            max_new_tokens=limit, repetition_penalty=1.0,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                            stopping_criteria=StoppingCriteriaList([TextStop(tokenizer, start, stops)]))
    for_item = []
    for item, ids in zip(items, output[:, start:].tolist(), strict=True):
        eos = tokenizer.eos_token_id in ids
        if eos:
            ids = ids[:ids.index(tokenizer.eos_token_id)]
        raw = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        completion = cut_at_stop(raw, stops)
        row = dict(task_id=item["task_id"], completion=completion,
                   stop_reason="text_stop" if completion != raw else ("eos" if eos else "length"))
        if task in XL_TASKS:
            row["raw_completion"] = raw
        if task != "cruxeval_o":
            row["solution"] = item["prompt"] + completion
        for_item.append(row)
    return for_item


def safe_batches(model, tokenizer, batch, task):
    try:
        rows = generate_batch(model, tokenizer, batch, task)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    else:
        yield rows
        return
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    print(f"Retrying CUDA allocation with batches of {mid}", flush=True)
    yield from safe_batches(model, tokenizer, batch[:mid], task)
    yield from safe_batches(model, tokenizer, batch[mid:], task)


def batch_schedule(task, count, uniform_size):
    if uniform_size is not None:
        return [{"items": count, "size": uniform_size}]
    first = {"humaneval_plus": count, "mbpp_plus": min(96, count)}.get(task, 0)
    return [{"items": n, "size": width} for n, width in ((first, 16), (count - first, 4)) if n]


def atomic_write(path, contents):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(contents)
    temporary.replace(path)


def inspect_series(root, variant, checkpoint_hash, task, batch_size):
    dataset = root / "data" / f"{task}.jsonl"
    items = json_lines(dataset)
    expected = [item["task_id"] for item in items]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError(f"Empty dataset or duplicate task IDs in {dataset}")
    path = root / "generations" / task / f"{variant}.jsonl"
    protocol = dict(task=task, checkpoint_sha256=checkpoint_hash,
                    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    generation="greedy direct base prompt, one attempt", max_new_tokens=TASKS[task][0],
                    stop_strings=list(TASKS[task][1]), batch_schedule=batch_schedule(task, len(items), batch_size))
    if variant == BASELINE_1_5B:
        protocol.update(model_id=BASE_1_5B_MODEL, revision=BASE_1_5B_REVISION)
    if variant == MBPP_JOINT:
        protocol["variant"] = MBPP_JOINT
    rows = json_lines(path) if path.exists() else []
    if [row["task_id"] for row in rows] != expected[:len(rows)]:
        raise ValueError(f"Unexpected order, missing or duplicate task IDs in {path}")
    for row, item in zip(rows, items):
        if not isinstance(row["completion"], str) or row["stop_reason"] not in {"length", "eos", "text_stop"}:
            raise ValueError(f"Invalid completion {row['task_id']} in {path}")
        if task != "cruxeval_o" and row["solution"] != item["prompt"] + row["completion"]:
            raise ValueError(f"Completion does not match prompt {item['task_id']} in {path}")
        if task in XL_TASKS:
            raw = row.get("raw_completion")
            if not isinstance(raw, str) or cut_at_stop(raw, TASKS[task][1]) != row["completion"]:
                raise ValueError(f"Raw completion does not match {item['task_id']} in {path}")
    manifest = path.with_suffix(".protocol.json")
    done = path.with_suffix(".done")
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Checkpoint, prompts or settings changed. Choose a new --run-dir: {path}")
    elif rows or done.exists():
        if (variant not in ORIGINAL_MODELS or checkpoint_hash != ORIGINAL_MODELS[variant]
                or protocol["dataset_sha256"] != ORIGINAL_PROMPTS.get(task)
                or protocol["batch_schedule"] != batch_schedule(task, len(items), None)):
            raise ValueError(f"Existing answers lack a matching original protocol. Choose a new --run-dir: {path}")
    if done.exists():
        marker = json.loads(done.read_text(encoding="utf-8"))
        if (len(rows) != len(items) or marker["rows"] != len(items)
                or marker["task"] != task or marker["dataset_sha256"] != protocol["dataset_sha256"]):
            raise ValueError(f"Completion marker does not match {path}")
        if variant == MBPP_JOINT and (marker.get("variant"), marker.get("checkpoint_sha256")) != (variant, checkpoint_hash):
            raise ValueError(f"Completion marker does not match {variant} checkpoint: {done}")
    return path, items, rows, protocol


def run_task(model, tokenizer, checkpoint, series):
    path, items, rows, protocol = series
    task = protocol["task"]
    path.parent.mkdir(exist_ok=True, parents=True)
    atomic_write(path.with_suffix(".protocol.json"), json.dumps(protocol, indent=2).encode())
    start = time.monotonic()
    cursor = 0
    # Preserve the bytes of completed rows, including historical Windows newlines.
    saved = path.read_bytes() if rows else b""
    if saved and not saved.endswith(b"\n"):
        saved += b"\n"
    completed = len(rows)
    for segment in protocol["batch_schedule"]:
        end = cursor + segment["items"]
        width = segment["size"]
        for offset in range(cursor, end, width):
            batch = items[max(offset, completed):min(offset + width, end)]
            if not batch:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for new_rows in safe_batches(model, tokenizer, batch, task):
                saved += "".join(json.dumps(row) + "\n" for row in new_rows).encode()
                atomic_write(path, saved)
                completed += len(new_rows)
                peak = torch.cuda.max_memory_reserved() / 1024**3
                print(f"{path.stem} {task}: {completed}/{len(items)}, {time.monotonic()-start:.0f}s, "
                      f"peak reserved {peak:.2f} GiB", flush=True)
        cursor = end
    if completed != len(items):
        raise RuntimeError(f"Incomplete run {path}")
    marker = dict(protocol, checkpoint=str(checkpoint), parameters=model.num_parameters(),
                  vocab_size=model.config.vocab_size, intermediate_size=model.config.intermediate_size,
                  torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), dtype=str(model.dtype), rows=completed)
    atomic_write(path.with_suffix(".done"), json.dumps(marker, indent=2).encode())


def checkpoint_for(variant, checkpoints, *, allow_download=False):
    source = checkpoints.get(variant)
    if variant == "baseline":
        return resolve_checkpoint(source or "Qwen/Qwen2.5-3B", revision=BASE_REVISION, allow_download=allow_download)
    if variant == BASELINE_1_5B:
        return resolve_checkpoint(source or BASE_1_5B_MODEL, revision=BASE_1_5B_REVISION, allow_download=allow_download)
    if variant == "vocab_only":
        return resolve_checkpoint(source or SURGERY / "vocab-only-checkpoint")
    if variant == MBPP_JOINT:
        if source is None:
            raise ValueError(f"Specify --mbpp-joint-checkpoint for {MBPP_JOINT}.")
        return resolve_checkpoint(source)
    if variant != "joint_1536_broad":
        raise ValueError(f"Unknown checkpoint variant: {variant}")
    if source:
        return resolve_checkpoint(source)
    candidates = sorted((SURGERY / "joint-surgery-1536-broad").glob("*/joint_checkpoint/config.json"))
    if len(candidates) != 1:
        raise ValueError("Specify --joint-checkpoint with the exact local joint checkpoint directory.")
    return candidates[0].parent


def _generate_variant(run_dir, tasks, variant, checkpoint, fingerprint, batch_size):
    model = tokenizer = None
    try:
        for task in tasks:
            directory = run_dir / "generations" / task
            directory.mkdir(parents=True, exist_ok=True)
            with FileLock(directory / f"{variant}.lock", timeout=0):
                series = inspect_series(run_dir, variant, fingerprint, task, batch_size)
                if series[0].with_suffix(".done").exists():
                    continue
                if model is None:
                    print(f"Loading {variant} from {checkpoint}", flush=True)
                    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, fix_mistral_regex=False)
                    tokenizer.padding_side = "left"
                    tokenizer.pad_token = tokenizer.eos_token
                    model = AutoModelForCausalLM.from_pretrained(
                        checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
                    ).to("cuda").eval()
                run_task(model, tokenizer, checkpoint, series)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def run_generation(run_dir, tasks, variants, *, check_only=False, batch_size=None, allow_download=False,
                   baseline_checkpoint=None, baseline_1_5b_checkpoint=None, vocab_checkpoint=None,
                   joint_checkpoint=None, mbpp_joint_checkpoint=None):
    """Verify or resume the selected checkpoint/task series, one model at a time."""
    if batch_size is not None and batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if run_dir is None:
        run_dir = humaneval_xl.DEFAULT_RUN_DIR if all(task in XL_TASKS for task in tasks) else DEFAULT_RUN
    if any(task in XL_TASKS for task in tasks):
        humaneval_xl.verify_prepared(run_dir)
    checkpoints = {
        "baseline": baseline_checkpoint,
        BASELINE_1_5B: baseline_1_5b_checkpoint,
        "vocab_only": vocab_checkpoint,
        "joint_1536_broad": joint_checkpoint,
        MBPP_JOINT: mbpp_joint_checkpoint,
    }
    old_threads = torch.get_num_threads()
    try:
        if not check_only:
            torch.set_num_threads(4)
        for variant in variants:
            checkpoint = checkpoint_for(variant, checkpoints, allow_download=allow_download).resolve()
            fingerprint = local_checkpoint_sha256(checkpoint)
            if variant == MBPP_JOINT:
                verify_mbpp_checkpoint(checkpoint, fingerprint)
            if variant == BASELINE_1_5B and fingerprint != BASE_1_5B_SHA256:
                raise ValueError(f"{checkpoint}: expected the complete {BASE_1_5B_MODEL} checkpoint at {BASE_1_5B_REVISION}, "
                                 f"SHA-256 {BASE_1_5B_SHA256}, found {fingerprint}")
            if check_only:
                print(f"{variant} checkpoint SHA-256: {fingerprint}")
                for task in tasks:
                    _, items, rows, _ = inspect_series(run_dir, variant, fingerprint, task, batch_size)
                    print(f"{variant} {task}: {len(rows)}/{len(items)} saved")
            else:
                _generate_variant(run_dir, tasks, variant, checkpoint, fingerprint, batch_size)
    finally:
        if not check_only:
            torch.set_num_threads(old_threads)
