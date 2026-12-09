"""Replay the Qwen2.5-7B paper's five code benchmarks from their public releases."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock

from neuron_ripper.experiments.code_benchmarks import cruxeval, evalplus, humaneval_xl
from neuron_ripper.storage import PROJECT_ROOT
from .channels import BUDGET_REMOVE, REMOVE, RULES, VOCAB_REMOVE, WIDTH, mask_digest

REFERENCES = PROJECT_ROOT / "references/qwen2.5-7b"
CHANNEL = tuple("channel_" + v for v in RULES)
MATCHED = ("matched_compute", "matched_base")
BUDGET = ("budget_compute", "budget_norm")
LABELS = (*CHANNEL, *MATCHED, "channel_norm", *BUDGET, "channel_wifv", "channel_mixed", "matched_vocab")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    cruxeval.write_atomic(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def verified_prompts(work):
    protocols = read(REFERENCES / "matched-gptq/report.json")["benchmark_protocol"]
    for task, protocol in protocols.items():
        path = work / "data" / f"{task}.jsonl"
        rows = cruxeval.jsonl_rows(path.read_bytes())
        if (digest(path) != protocol["dataset_sha256"] or len({r["task_id"] for r in rows}) != len(rows)
                or len(rows) != protocol["rows"]):
            raise ValueError(f"{path}: prompts differ from the paper")
    return protocols


def verify_workers():
    specs = read(REFERENCES / "code-benchmarks/report.json")["benchmarks"]
    for task, spec in specs.items():
        ref = spec["protocol"]
        if task in evalplus.RELEASES:
            worker = evalplus.HERE / "worker.py"
            release = evalplus.RELEASES[task]
            pinned = (release.sha256, evalplus.COMMIT)
            expected = (ref["dataset_sha256"], ref["evaluator_commit"])
        elif task == "cruxeval_o":
            worker = cruxeval.WORKER
            pinned = (cruxeval.REVISION, cruxeval.DEFAULT_IMAGE, cruxeval.SOURCES["evaluation/utils_execute.py"][1])
            expected = (ref["dataset_revision"], ref["docker_image"], ref["executor_sha256"])
        else:
            worker = humaneval_xl.WORKER
            pinned = (humaneval_xl.REVISION, humaneval_xl.EXECUTOR_HASH)
            expected = (ref["dataset_revision"], ref["executor_sha256"])
        if pinned != expected or digest(worker) != ref["worker_sha256"]:
            raise ValueError(f"{task}: evaluator sources differ from the paper")


def prepare_benchmark(work, *, offline=False):
    work = Path(work)
    verify_workers()
    evalplus.prepare(work, archive_dir=None, offline=offline)
    cruxeval.prepare(work, offline=offline)
    humaneval_xl.prepare(work, offline=offline)
    return verified_prompts(work)


def quantization_receipt(checkpoint, label):
    """Bind the label to the actual mask, text protocol, quantized files and reload."""
    from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256

    variant = label.split("_", 1)[1]
    matched = read(REFERENCES / "matched-gptq/report.json")
    channel = read(REFERENCES / "channel-selection/report.json")
    receipt = read(checkpoint / "provenance/receipt.json")
    if label in MATCHED or label == "matched_vocab":
        cal_variant = "compute" if label == "matched_vocab" else variant
        calibration = matched["calibration"]["variants"][cal_variant]["input_ids_jsonl_sha256"]
    else:
        calibration = channel["variants"]["compute"]["calibration_input_jsonl_sha256"]
    if variant == "base":
        if receipt["pruning"] is not None or receipt["source_sha256"] != channel["pruning"]["parent_checkpoint_sha256"]:
            raise ValueError(f"{label}: expected the published original BF16 model")
        shape = (152064, 18944)
    else:
        removed = VOCAB_REMOVE if variant == "vocab" else (BUDGET_REMOVE if label in BUDGET else REMOVE)
        pruning = receipt["pruning"]
        if (pruning["rule"], pruning.get("removed_per_layer", REMOVE), pruning["removed_sha256"]) != (
                variant, removed, mask_digest(variant, removed)):
            raise ValueError(f"{label}: incorrect pruning mask")
        shape = (98944, WIDTH - removed)
    config = read(checkpoint / "config.json")
    if ((config["vocab_size"], config["intermediate_size"]) != shape
            or config["quantization_config"] != matched["quantization_settings"]["quantization"]
            or receipt["reload"]["finite_logits"] is not True or receipt["reload"]["logits_shape"] != [1, shape[0]]
            or receipt["quantized_projections"] != 196 or receipt["calibration_jsonl_sha256"] != calibration
            or receipt["weight_bytes"] != sum(p.stat().st_size for p in checkpoint.glob("*.safetensors"))
            or receipt["checkpoint_sha256"] != local_checkpoint_sha256(checkpoint)):
        raise ValueError(f"{label}: checkpoint or calibration failed verification")
    return receipt


class _Tee:
    """Keep normal console progress and a copy of the exact timing lines."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def generate(work, label, checkpoint):
    import torch
    from gptqmodel import GPTQModel
    from transformers import AutoTokenizer
    from neuron_ripper.experiments.code_benchmarks.generate import inspect_series, run_task

    if label not in LABELS:
        raise ValueError(f"Unknown control: {label}")
    work, checkpoint = Path(work), Path(checkpoint)
    protocols = verified_prompts(work)
    receipt = quantization_receipt(checkpoint, label)
    fingerprint, weight_bytes = receipt["checkpoint_sha256"], receipt["weight_bytes"]
    reference = read(REFERENCES / "matched-gptq/report.json")["models"]["base"]["reload"]
    versions = {name: version(name) for name in reference["versions"]}
    if versions != reference["versions"]:
        raise ValueError(f"The experiment uses {reference['versions']}; found {versions}")
    runtime = dict(checkpoint_sha256=fingerprint, quantization=receipt, gpu=torch.cuda.get_device_name(),
                   versions=versions, backend="triton", dtype="float16", attention="sdpa")
    meta = work / f"{label}.runtime.json"
    model = tokenizer = None
    with FileLock(str(meta) + ".lock", timeout=0):
        if meta.exists() and read(meta) != runtime:
            raise ValueError(f"{meta}: checkpoint or runtime changed; use a new output directory")
        write(meta, runtime)
        for task, protocol in protocols.items():
            series = inspect_series(work, label, fingerprint, task, None)
            gen, items, previous, current = series
            if dict(protocol, checkpoint_sha256=fingerprint) != dict(current, rows=len(items)):
                raise ValueError(f"Decoding settings changed for {task}")
            done = gen.with_suffix(".done")
            if done.is_file():
                marker = read(done)
                if marker["checkpoint_sha256"] != fingerprint:
                    raise ValueError(f"{done}: checkpoint changed")
                # The shared generator commits .done before we add the response hash.
                current_hash = digest(gen)
                if marker.get("generation_sha256", current_hash) != current_hash:
                    raise ValueError(f"{gen}: responses changed after generation")
                if "generation_sha256" not in marker:
                    write(done, dict(marker, generation_sha256=current_hash))
                continue
            if model is None:
                free, total = torch.cuda.mem_get_info()
                if free <= weight_bytes + 384 * 2**20:
                    raise RuntimeError(f"Insufficient GPU memory to load {checkpoint} ({free / 2**30:.2f} GiB free)")
                torch.set_num_threads(3)
                torch.cuda.set_per_process_memory_fraction((free - 384 * 2**20) / total)
                tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
                tokenizer.padding_side, tokenizer.pad_token = "left", tokenizer.eos_token
                quantized = GPTQModel.load(str(checkpoint), device="cuda", backend="triton", torch_dtype=torch.float16,
                                           attn_implementation="sdpa", trust_remote_code=False)
                model = quantized.model.eval()
            gen.parent.mkdir(parents=True, exist_ok=True)
            with gen.with_suffix(".progress.log").open("a", encoding="utf-8") as log:
                print(f"start {len(previous)}", file=log, flush=True)
                with redirect_stdout(_Tee(sys.stdout, log)):
                    run_task(model, tokenizer, checkpoint, series)
            write(done, dict(read(done), generation_sha256=digest(gen)))


def resources(generation, rows):
    log = generation.with_suffix(".progress.log")
    if not log.is_file():
        return {"complete_timing": False}
    parts = re.split(r"^start (\d+)$", log.read_text(encoding="utf-8"), flags=re.M)
    if parts[0].strip():
        return {"complete_timing": False}
    prefix = re.escape(f"{generation.stem} {generation.parent.name}: ")
    point = re.compile(prefix + rf"(\d+)/{rows}, (\d+)s, peak reserved (\d+\.\d+) GiB")
    completed = oom_splits = 0
    peak = 0.0
    segments = []
    for start, body in zip(parts[1::2], parts[2::2], strict=True):
        if int(start) != completed:
            return {"complete_timing": False}
        elapsed = pending_splits = 0
        for line in body.strip().splitlines():
            if re.fullmatch(r"Retrying CUDA allocation with batches of \d+", line):
                pending_splits += 1
                continue
            match = point.fullmatch(line)
            if match is None:
                return {"complete_timing": False}
            after, seconds = int(match[1]), int(match[2])
            if not completed < after <= rows or seconds < elapsed:
                return {"complete_timing": False}
            completed, elapsed = after, seconds
            peak = max(peak, float(match[3]))
            oom_splits += pending_splits
            pending_splits = 0
        # A timestamp follows the atomic answer write. Time or retries after this
        # point may belong to an interrupted batch that produced no saved answers.
        if completed > int(start):
            segments.append({"start_rows": int(start), "end_rows": completed, "seconds": elapsed})
    if completed != rows or not segments:
        return {"complete_timing": False}
    report = {"complete_timing": True, "generation_seconds": sum(s["seconds"] for s in segments),
              "peak_reserved_gib": peak, "oom_splits": oom_splits}
    if len(segments) > 1:
        report["timed_segments"] = segments
    return report


def scoring_images():
    reference = read(REFERENCES / "code-benchmarks/report.json")["benchmarks"]["humaneval_plus"]["protocol"]
    inspect = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", evalplus.DEFAULT_IMAGE],
                             capture_output=True, text=True)
    # A clean build can have a different image ID. Always rebuild unknown tags from the tracked recipe.
    if inspect.returncode or inspect.stdout.strip() != reference["docker_image_id"]:
        evalplus.build_image(evalplus.DEFAULT_IMAGE)
    if subprocess.run(["docker", "image", "inspect", cruxeval.DEFAULT_IMAGE], capture_output=True).returncode:
        subprocess.run(["docker", "pull", cruxeval.DEFAULT_IMAGE], check=True)
    return evalplus.image_info(evalplus.DEFAULT_IMAGE)


def score(work, labels):
    work = Path(work)
    labels = tuple(labels)
    if not labels or len(set(labels)) != len(labels) or not set(labels) <= set(LABELS):
        raise ValueError(f"Choose one or more distinct paper control labels from {LABELS}")
    labels = tuple(label for label in LABELS if label in labels)
    if labels == CHANNEL:
        group = "channels"
    elif labels == MATCHED:
        group = "matched"
    elif labels == BUDGET:
        group = "budget"
    elif labels == (*CHANNEL, *MATCHED):
        group = "all"
    else:
        group = "-".join(labels)
    output = work / f"comparison-{group}.json"
    with FileLock(str(work / ".scoring.lock"), timeout=0):
        report = score_series(work, labels)
        write(output, report)
    print(f"Saved {output}", flush=True)
    return report


def score_series(work, labels):
    protocols = verified_prompts(work)
    verify_workers()
    for name in cruxeval.SOURCES:
        cruxeval.upstream_file(work, name)
    humaneval_xl.verify_prepared(work)
    runtimes = {label: read(work / f"{label}.runtime.json") for label in labels}
    for label in labels:
        for task, protocol in protocols.items():
            done = work / "generations" / task / f"{label}.done"
            marker = read(done)
            expected = dict(protocol, checkpoint_sha256=runtimes[label]["checkpoint_sha256"])
            if (any(marker.get(k) != v for k, v in expected.items())
                    or marker["generation_sha256"] != digest(done.with_suffix(".jsonl"))):
                raise ValueError(f"{done}: completed generation has an incompatible protocol")
            expected.pop("rows")
            if read(done.with_suffix(".protocol.json")) != expected:
                raise ValueError(f"{done}: recorded decoding differs from the paper")
    image = scoring_images()
    for task in evalplus.RELEASES:
        for label in labels:
            previous = work / "scores" / task / f"{label}.metadata.json"
            reuse = previous.exists() and read(previous).get("image_id") == image["Id"]
            evalplus.score(work, image, task, "score", label, resume=reuse)
    cruxeval.score_run(work, labels)
    humaneval_xl.score_run(work, labels)
    report = collect_results(work, runtimes, protocols)
    report.update(evalplus_image_id=image["Id"], python_image=cruxeval.DEFAULT_IMAGE)
    return report


def collect_results(work, runtimes, protocols):
    from .results import mixed_comparison, pruning_budget_comparison, summarize, vocab_comparison, weight_norm_comparison, wifv_comparison

    verdicts, series, timing = {}, {}, {}
    for label in runtimes:
        verdicts[label], series[label] = {}, {}
        for task, protocol in protocols.items():
            path = work / "scores" / task / f"{label}.jsonl"
            generation = work / "generations" / task / f"{label}.jsonl"
            meta = read(path.with_suffix(".metadata.json"))
            ids = [r["task_id"] for r in cruxeval.jsonl_rows((work / "data" / f"{task}.jsonl").read_bytes())]
            answers = cruxeval.jsonl_rows(generation.read_bytes())
            rows = cruxeval.jsonl_rows(path.read_bytes())
            if ([r["task_id"] for r in answers] != ids or [r["task_id"] for r in rows] != ids
                    or any(type(r["passed"]) is not bool for r in rows)
                    or meta["scores_sha256"] != digest(path) or meta["generation_sha256"] != digest(generation)
                    or (meta["total"], meta["passed"]) != (len(ids), sum(r["passed"] for r in rows))):
                raise ValueError(f"{path}: scores, generations and ordered task IDs must agree")
            verdicts[label][task] = {r["task_id"]: r["passed"] for r in rows}
            series[label][task] = dict(scores_sha256=meta["scores_sha256"], generation_sha256=meta["generation_sha256"],
                                       dataset_sha256=protocol["dataset_sha256"], **resources(generation, len(ids)))
            if label in BUDGET and task == "cruxeval_o":
                reasons = Counter(eos=0, length=0, text_stop=0)
                reasons.update(row["stop_reason"] for row in answers)
                series[label][task]["stop_reason_counts"] = dict(reasons)
        timings = list(series[label].values())
        if all(s["complete_timing"] for s in timings):
            timing[label] = {"complete_timing": True, "generation_seconds": sum(s["generation_seconds"] for s in timings),
                             "peak_reserved_gib": max(s["peak_reserved_gib"] for s in timings),
                             "oom_splits": sum(s["oom_splits"] for s in timings)}
        else:
            timing[label] = {"complete_timing": False}
    report = {"primary": "program_generation_542", "protocol": protocols, "runtime": runtimes,
              "series": series, "generation": timing, "results": summarize(verdicts)}
    if "channel_norm" in verdicts:
        report["weight_norm_comparison"] = weight_norm_comparison(verdicts["channel_norm"])
    if "channel_wifv" in verdicts:
        report["wifv_comparison"] = wifv_comparison(verdicts["channel_wifv"])
    if "channel_mixed" in verdicts:
        report["mixed_comparison"] = mixed_comparison(verdicts["channel_mixed"])
    if "matched_vocab" in verdicts:
        report["vocab_comparison"] = vocab_comparison(verdicts["matched_vocab"])
    if all(label in verdicts for label in BUDGET):
        report["pruning_budget_comparison"] = pruning_budget_comparison(*(verdicts[label] for label in BUDGET))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate_args = commands.add_parser("generate", help="Generate inside the pinned GPTQ container")
    generate_args.add_argument("work", type=Path)
    generate_args.add_argument("label", choices=LABELS)
    generate_args.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    generate(args.work, args.label, args.checkpoint)
