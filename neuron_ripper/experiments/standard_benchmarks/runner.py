"""Run standard lm-evaluation-harness benchmarks on baseline vs pruned checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers

from neuron_ripper.evaluation.lm_eval_bench import BENCHMARK_PRESETS, run_lm_eval
from neuron_ripper.experiments import MODEL_HELP, ModelHelpFormatter
from neuron_ripper.models.checkpoints import local_checkpoint_sha256
from neuron_ripper.models.loader import load_model
from neuron_ripper.models.registry import ModelSourceChoices
from neuron_ripper.models.swiglu.rebuild import architecture_report
from neuron_ripper.storage import default_run_dir
from .report import write_summary

__all__ = ("main",)


def _git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=MODEL_HELP, formatter_class=ModelHelpFormatter)
    parser.add_argument(
        "--suite",
        default="comparison",
        metavar="NAME",
        help="Short name used to group runs under runs/benchmarks/.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        default=argparse.SUPPRESS,
        choices=ModelSourceChoices(labeled=True),
        metavar="LABEL=MODEL",
        help="Required. Give each Hugging Face model ID or local checkpoint directory a label. "
             "The first model is the baseline. See model IDs below.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(BENCHMARK_PRESETS),
        default="paper_core",
        help="Choose the task set used when --tasks is omitted.",
    )
    parser.add_argument("--tasks", nargs="+", default=None, metavar="TASK",
                        help="Override the preset with installed lm-eval task names, e.g. "
                             + ", ".join(BENCHMARK_PRESETS["paper_full"]) + ".")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"), help="Evaluation device.")
    parser.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"),
                        help="Model compute precision.")
    parser.add_argument("--batch-size", default="auto", metavar="N|auto",
                        help="Examples per batch, or 'auto' to let lm-eval choose the size.")
    parser.add_argument("--num-fewshot", type=int, default=None, metavar="N",
                        help="Number of demonstrations per prompt. Omit to use each task's own setting.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Evaluate up to N examples per task. Omit to use the full datasets.",
    )
    parser.add_argument(
        "--log-samples",
        action="store_true",
        default=False,
        help="Save per-example lm-eval outputs into separate samples_<label>.json files.",
    )
    parser.add_argument("--output", type=Path, default=None, metavar="NEW_DIR",
                        help="New directory for scores and samples. Omit to create a timestamped run directory.")
    args = parser.parse_args()

    tasks = list(args.tasks) if args.tasks else list(BENCHMARK_PRESETS[args.preset])
    batch_size: int | str = int(args.batch_size) if str(args.batch_size).isdigit() else args.batch_size

    pairs = [item.split("=", 1) for item in args.models]

    tag = f"{args.suite}-{args.preset}" + (f"-lim{args.limit}" if args.limit else "")
    output = (args.output or default_run_dir("benchmarks", tag)).resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    evaluated: list[dict] = []
    saved_samples: dict[str, dict] = {}
    lm_eval_version: str | None = None
    task_versions: dict = {}

    for label, source in pairs:
        print(f"\n=== Evaluating [{label}]: {source} ===", flush=True)
        src_path = Path(source).expanduser()
        ckpt_sha = local_checkpoint_sha256(src_path.resolve()) if src_path.is_dir() else None

        model, tokenizer = _load_any_checkpoint(source, device=args.device, dtype=args.dtype)
        arch = architecture_report(model)

        eval_out = run_lm_eval(
            model,
            tokenizer,
            tasks,
            batch_size=batch_size,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
            log_samples=args.log_samples,
        )

        if args.log_samples and "samples" in eval_out:
            saved_samples[label] = eval_out.pop("samples")

        lm_eval_version = lm_eval_version or eval_out.get("lm_eval_version")
        task_versions = task_versions or eval_out.get("task_versions", {})

        evaluated.append({
            "label": label,
            "source": source,
            "checkpoint_sha256": ckpt_sha,
            "unique_parameters": arch["unique_parameters"],
            "vocab_size": arch["vocab_size"],
            "intermediate_size": int(model.config.intermediate_size),
            "eval": eval_out,
        })

        print(
            f"  [{label}] Mean = {eval_out['mean_score'] * 100.0:.2f}% | "
            + " | ".join(
                f"{t}={s['value'] * 100.0:.2f}%"
                for t, s in eval_out["scores"].items()
            ),
            flush=True,
        )

        del model, tokenizer
        gc.collect()
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "suite": args.suite,
        "preset": args.preset if args.tasks is None else "custom",
        "tasks": tasks,
        "task_versions": task_versions,
        "limit": args.limit,
        "num_fewshot": args.num_fewshot,
        "device": args.device,
        "dtype": args.dtype,
        "git_commit": _git_commit(),
        "lm_eval": lm_eval_version,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "models": evaluated,
    }

    with TemporaryDirectory(dir=output.parent, prefix=".lm-eval-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        for label, samples in saved_samples.items():
            safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
            (stage / f"samples_{safe_label}.json").write_text(
                json.dumps(samples, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        write_summary(report, stage / "summary.md")
        stage.rename(output)

    print(f"\nDone! Summary written to: {output / 'summary.md'}", flush=True)


def _load_any_checkpoint(source: str, *, device: str, dtype: str):
    """Load either a local checkpoint directory or a Hugging Face model ID."""
    path = Path(source).expanduser()
    if path.is_dir():
        return load_model(path.resolve(), device=device, dtype=dtype, allow_download=False)
    return load_model(source, device=device, dtype=dtype, allow_download=True)


r"""
# PowerShell
python -m neuron_ripper.experiments.standard_benchmarks.runner `
    --suite qwen25-1.5b `
    --models baseline=Qwen/Qwen2.5-1.5B `
    --preset paper_core `
    --tasks arc_easy arc_challenge hellaswag winogrande belebele_rus_Cyrl `
    --device cuda `
    --dtype bfloat16 `
    --batch-size 1 `
    --num-fewshot 0 `
    --limit 50 `
    --log-samples `
    --output runs/benchmarks/qwen25-1.5b-paper_core-lim50/run-01

# Bash
python -m neuron_ripper.experiments.standard_benchmarks.runner \
    --suite qwen25-1.5b \
    --models baseline=Qwen/Qwen2.5-1.5B \
    --preset paper_core \
    --tasks arc_easy arc_challenge hellaswag winogrande belebele_rus_Cyrl \
    --device cuda \
    --dtype bfloat16 \
    --batch-size 1 \
    --num-fewshot 0 \
    --limit 50 \
    --log-samples \
    --output runs/benchmarks/qwen25-1.5b-paper_core-lim50/run-01
"""
if __name__ == "__main__":
    main()
