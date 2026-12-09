"""Reproduce the pruning and quantization controls in article/main.tex."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from filelock import FileLock

from .channels import (
    BUDGET_REMOVE,
    CHANNELS,
    REFS,
    REMOVE,
    ROOT,
    RULES,
    VOCAB_REMOVE,
    profile,
    profile_mixed,
    published_mask,
    weight_norm_mask,
)
from .inputs import bf16_directory, calibration, compact_parameter_count, export, source_model, write_vocab

PACKAGE = "neuron_ripper.experiments.paper_controls"
IMAGE = "neuron-ripper-gptq:2.2.0"
GROUPS = {"channels": tuple("channel_" + rule for rule in RULES),
          "matched": ("matched_base", "matched_compute"), "norm": ("channel_norm",),
          "budget": ("budget_compute", "budget_norm"), "wifv": ("channel_wifv",), "mixed": ("channel_mixed",),
          "vocab": ("matched_vocab",)}


def pruning_rule(label):
    group, rule = label.split("_", 1)
    if rule == "vocab":
        return rule, VOCAB_REMOVE
    return rule, BUDGET_REMOVE if group == "budget" else REMOVE


def docker_job(module, arguments, output, weights):
    # HF snapshot files usually link to ../../blobs/<hash>. Preserve that layout
    # inside Docker while exposing only this model repository's cache.
    host_model, container_model = weights, "/model"
    if weights.parent.name == "snapshots" and (weights.parent.parent / "blobs").is_dir():
        host_model = weights.parent.parent
        container_model = "/model/snapshots/" + weights.name
    arguments = [container_model if arg == "/model" else arg for arg in arguments]
    settings = ["docker", "run", "--rm", "--gpus", "all", "--pull", "never", "--network", "none",
                "--workdir", "/work", "--entrypoint", "python"]
    memory, swap = ("12g", "16g") if module == "gptq" else ("10g", "12g")
    settings.extend(["--memory", memory, "--memory-swap", swap])
    for var in ("PYTHONPATH=/work", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "PYTHONDONTWRITEBYTECODE=1",
                "OMP_NUM_THREADS=3", "MKL_NUM_THREADS=3", "TOKENIZERS_PARALLELISM=false"):
        settings.extend(["-e", var])
    for local, container, writable in ((ROOT / "neuron_ripper", "/work/neuron_ripper", False),
                                        (ROOT / "references", "/work/references", False),
                                        (host_model, "/model", False), (output, "/output", True)):
        if not local.is_dir():
            raise FileNotFoundError(local)
        settings.extend(["--mount", f"type=bind,source={local},target={container}" + ("" if writable else ",readonly")])
    subprocess.run([*settings, IMAGE, "-u", "-m", PACKAGE + "." + module, *arguments], check=True)


def calibration_hash(label):
    if label.startswith("matched_"):
        manifest = json.loads((REFS / "matched-gptq/report.json").read_bytes())["calibration"]
        variant = "compute" if label == "matched_vocab" else label.removeprefix("matched_")
        return manifest["variants"][variant]["input_ids_jsonl_sha256"]
    return json.loads((CHANNELS / "report.json").read_bytes())["variants"]["compute"]["calibration_input_jsonl_sha256"]


def check_output_space(out, labels, action):
    """Count only unpublished model directories on the selected output volume."""
    required = 0
    metadata_bytes = 16 * 2**20
    if action in ("export", "run"):
        for rule, count in {pruning_rule(label) for label in labels}:
            if rule != "base" and not bf16_directory(out, rule, count).exists():
                required += 2 * compact_parameter_count(count) + metadata_bytes
    if action in ("quantize", "run"):
        reference = json.loads((REFS / "matched-gptq/report.json").read_bytes())["models"]
        for label in labels:
            if not (out / "int4" / label).exists():
                variant = "base" if label == "matched_base" else "compute"
                required += reference[variant]["quantization"]["weight_bytes"] + metadata_bytes
    free = shutil.disk_usage(out).free
    if free < required:
        raise OSError(f"{out}: {free / 2**30:.1f} GiB free; the selected model exports need about "
                      f"{required / 2**30:.1f} GiB. Choose another --output or a single --variant.")


def execute(args):
    labels = GROUPS[args.control] if args.control else GROUPS["channels"] + GROUPS["matched"]
    if args.variant:
        if args.control and args.variant not in labels:
            raise ValueError(f"{args.variant} does not belong to group {args.control}")
        labels = (args.variant,)
    out = args.output.resolve()
    code = out / "code"
    if args.action == "publish":
        if labels == GROUPS["wifv"]:
            from .results import publish_wifv
            publish_wifv(out)
            return
        if labels == GROUPS["mixed"]:
            from .results import publish_mixed
            publish_mixed(out)
            return
        if labels == GROUPS["vocab"]:
            from .results import publish_vocab
            publish_vocab(out)
            return
        raise ValueError("publish requires --control wifv, --control mixed, or --control vocab")
    if args.action == "verify":
        from .results import verify_published
        for rule, count in {pruning_rule(label) for label in labels}:
            if rule != "base":
                published_mask(rule, count)
        verify_published()
        return
    from . import benchmark
    out.mkdir(parents=True, exist_ok=True)
    if args.action in ("export", "quantize", "run"):
        check_output_space(out, labels, args.action)
    if args.action == "score":
        benchmark.score(code, list(labels))
        return
    source = None
    if args.action in ("prepare", "profile", "export", "run") or (args.action == "quantize" and "matched_base" in labels):
        source = source_model(args.base)
    if args.action in ("prepare", "run"):
        calibration(source, out, args.wikitext)
        benchmark.prepare_benchmark(code)
        if args.action == "prepare":
            return
    if args.action == "profile":
        count = pruning_rule(labels[0])[1]
        if any(pruning_rule(label)[0] == "norm" for label in labels):
            removed = weight_norm_mask(source, count)
            if not (removed == published_mask("norm", count)).all():
                raise ValueError("Weight norms selected different channel IDs from the published mask")
            print(f"Verified all {removed.size} weight-norm channel IDs against the BF16 model", flush=True)
            if len(labels) == 1:
                return
        write_vocab(source, out / "tokenizer", count)
        if labels == GROUPS["mixed"]:
            profile_mixed(source, out / "tokenizer", out, count)
        else:
            profile(source, out / "tokenizer", out, count, wifv=labels == GROUPS["wifv"])
        return
    for label in labels:
        rule, count = pruning_rule(label)
        bf16 = source if rule == "base" else bf16_directory(out, rule, count)
        if args.action in ("export", "run") and rule != "base":
            export(source, out, rule, count)
        if args.action in ("quantize", "run"):
            inputs = label if label.startswith("matched_") else "channel"
            if label == "matched_vocab" and not (out / "calibration" / "matched_vocab.jsonl").is_file():
                inputs = "matched_compute"
            if hashlib.sha256((out / "calibration" / (inputs + ".jsonl")).read_bytes()).hexdigest() != calibration_hash(label):
                raise ValueError(f"{label}: calibration inputs changed after preparation")
            (out / "int4").mkdir(exist_ok=True)
            docker_job("gptq", ["/model", f"/output/calibration/{inputs}.jsonl", f"/output/int4/{label}"], out, bf16)
        if args.action in ("generate", "run"):
            docker_job("benchmark", ["generate", "/output/code", label, "/model"], out, out / "int4" / label)
    if args.action == "run":
        benchmark.score(code, list(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "run", "prepare", "profile", "export", "quantize", "generate", "score", "publish"))
    parser.add_argument("--control", choices=tuple(GROUPS), default=None,
                        help="budget removes 3840 channels/layer; the other controls remove 1920. Default: channels and matched.")
    parser.add_argument("--variant", choices=sum(GROUPS.values(), ()), default=None,
                        help="Default: all models of the selected control.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper-controls", help="Dedicated experiment directory.")
    parser.add_argument("--base", type=Path, default=None, help="Local copy of the exact public BF16 snapshot. Default: HF cache.")
    parser.add_argument("--wikitext", type=Path, default=None, help="Local pinned WikiText-2 train parquet. Default: HF cache.")
    args = parser.parse_args()
    if args.action == "verify":
        execute(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output / ".control.lock"), timeout=0):
            execute(args)


# PowerShell
# python -m neuron_ripper.experiments.paper_controls.runner run `
#     --control matched `
#     --output runs/paper-controls
#
# Bash
# python -m neuron_ripper.experiments.paper_controls.runner run \
#     --control matched \
#     --output runs/paper-controls
if __name__ == "__main__":
    main()
