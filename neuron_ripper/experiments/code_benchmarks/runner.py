"""Compare code generation on EvalPlus, CRUXEval and bilingual HumanEval-XL."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from neuron_ripper.datasets.mbpp import load_mbpp_calibration
from neuron_ripper.models.checkpoints import local_checkpoint_sha256, resolve_checkpoint
from neuron_ripper.storage import PROJECT_ROOT

from . import (BASE_REVISION, DEFAULT_VARIANTS, MBPP_JOINT, MBPP_MODELS, PUBLIC_PAIR,
               SUPPORTED_VARIANTS, cruxeval, evalplus, humaneval_xl, report,
               selected_comparison, verify_mbpp_checkpoint)
from .humaneval_xl import report as xl_report


SURGERY = PROJECT_ROOT / "runs/Qwen/Qwen2.5-3B/joint-surgery-1536-mbpp-train-compute/manual"
CORE_TASKS = (*evalplus.RELEASES, "cruxeval_o")


class BenchmarkParser(argparse.ArgumentParser):
    """Display defaults on each stage and its nested score/report commands."""

    def __init__(self, **kwargs):
        super().__init__(formatter_class=argparse.ArgumentDefaultsHelpFormatter, **kwargs)


def prepare_data(dataset="all", run_dir=None, archive_dir=None, offline=False):
    if dataset in ("all", "evalplus"):
        evalplus.prepare(run_dir or evalplus.DEFAULT_RUN_DIR, archive_dir=archive_dir, offline=offline)
    if dataset in ("all", "cruxeval"):
        cruxeval.prepare(run_dir or cruxeval.DEFAULT_RUN_DIR, offline=offline)
    if dataset in ("all", "humaneval-xl"):
        humaneval_xl.prepare(run_dir or humaneval_xl.DEFAULT_RUN_DIR, offline=offline)


def generate(run_dir, tasks, variants, **options):
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "garbage_collection_threshold:0.80")
    from .generate import run_generation

    run_generation(run_dir, tasks, variants, **options)


def check(variants):
    pairs, metadata = load_mbpp_calibration()
    print(f"Calibration: {len(pairs)} MBPP pairs, SHA-256 {metadata['pairs_sha256']}", flush=True)
    eval_image = evalplus.image_info(evalplus.DEFAULT_IMAGE)
    python_image = cruxeval.docker_image_id(cruxeval.DEFAULT_IMAGE)
    print(f"Docker scoring images: {eval_image['Id']}, {python_image}", flush=True)
    for task in evalplus.RELEASES:
        evalplus.verified_inputs(evalplus.DEFAULT_RUN_DIR, task, None)
    for source in ("data/cruxeval.jsonl", "evaluation/utils_execute.py"):
        cruxeval.upstream_file(cruxeval.DEFAULT_RUN_DIR, source)
    pending = MBPP_JOINT in variants and not SURGERY.exists()
    if pending:
        variants = [v for v in variants if v != MBPP_JOINT]
    for suite, tasks in ((evalplus, CORE_TASKS), (humaneval_xl, humaneval_xl.TASKS)):
        generate(suite.DEFAULT_RUN_DIR, tasks, variants, check_only=True,
                 mbpp_joint_checkpoint=SURGERY / "joint_checkpoint")
    if pending:
        print(f"New checkpoint pending: {SURGERY / 'joint_checkpoint'}")


def calibrate():
    if not SURGERY.exists():
        base = resolve_checkpoint("Qwen/Qwen2.5-3B", revision=BASE_REVISION)
        env = os.environ.copy()
        env.setdefault("PYTORCH_ALLOC_CONF", "garbage_collection_threshold:0.80")
        # Release the calibration model and its GPU allocations before generation.
        subprocess.run([sys.executable, "-u", "-m", "neuron_ripper.experiments.joint_surgery.runner",
                        "--model", str(base), "--calibration", "mbpp-train", "--calibration-span", "compute",
                        "--count", "1536", "--device", "cuda", "--dtype", "bfloat16", "--ppl-batch-size", "1",
                        "--output", str(SURGERY)], cwd=PROJECT_ROOT, env=env, check=True)
    checkpoint = SURGERY / "joint_checkpoint"
    digest = local_checkpoint_sha256(checkpoint)
    if digest is None:
        raise FileNotFoundError(f"Missing calibrated checkpoint: {checkpoint}")
    verify_mbpp_checkpoint(checkpoint, digest)
    print(f"Verified calibrated checkpoint: {checkpoint}", flush=True)


def benchmark(variants, *, xl):
    checkpoint = SURGERY / "joint_checkpoint"
    if MBPP_JOINT in variants and not checkpoint.is_dir():
        raise FileNotFoundError(f"Run the calibrate stage first. Expected checkpoint under {SURGERY}")
    if xl:
        run_dir = humaneval_xl.DEFAULT_RUN_DIR
        generate(run_dir, humaneval_xl.TASKS, variants, mbpp_joint_checkpoint=checkpoint)
        humaneval_xl.score_run(run_dir, variants)
        if set(variants) == set(MBPP_MODELS):
            summary = xl_report.write_report(run_dir, mode="mbpp")
        else:
            summary = xl_report.write_report(run_dir, variants=variants)
        print(summary)
    else:
        run_dir = evalplus.DEFAULT_RUN_DIR
        generate(run_dir, CORE_TASKS, variants, mbpp_joint_checkpoint=checkpoint)
        evalplus.score_run(run_dir, variants)
        cruxeval.score_run(run_dir, variants)
        if set(variants) == set(MBPP_MODELS):
            report.write_report(run_dir, mbpp_calibrated=True)
        else:
            report.write_report(run_dir, variants=variants)


def main(argv=None):
    parser = BenchmarkParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("prepare", help="Download datasets and prepare Docker scorers")
    data = stages.add_parser("prepare-data", help="Prepare datasets without Docker")
    data.add_argument("dataset", choices=("all", "evalplus", "cruxeval", "humaneval-xl"), nargs="?", default="all",
                      help="Datasets to prepare")
    data.add_argument("--run-dir", type=Path, default=None, metavar="DIR",
                      help="Output directory (auto: runs/code-bench-3b or runs/humaneval-xl-3b)")
    data.add_argument("--archive-dir", type=Path, default=None, metavar="DIR",
                      help="Additional directory containing pinned EvalPlus archives")
    data.add_argument("--offline", action="store_true", default=False, help="Require locally cached data")

    for stage, help_text in (("check", "Verify local inputs and saved generations"),
                             ("core", "Run HumanEval+, MBPP+ and CRUXEval-O"), ("xl", "Run HumanEval-XL in EN and RU"),
                             ("all", "Calibrate and run both suites")):
        group = stages.add_parser(stage, help=help_text)
        group.add_argument("--variants", nargs="+", choices=MBPP_MODELS, default=PUBLIC_PAIR,
                           help="At least two distinct Qwen2.5 checkpoint variants to compare")
    stages.add_parser("calibrate", help="Build or verify the MBPP-calibrated checkpoint")

    generation = stages.add_parser("generate", help="Generate completions or inspect a saved series")
    generation.add_argument("--run-dir", type=Path, default=None, metavar="DIR",
                            help="Run directory (auto: runs/humaneval-xl-3b for XL only, runs/code-bench-3b otherwise)")
    generation.add_argument("--tasks", choices=(*CORE_TASKS, *humaneval_xl.TASKS), nargs="+", default=CORE_TASKS,
                            help="Datasets for generation or inspection")
    generation.add_argument("--variants", choices=SUPPORTED_VARIANTS, nargs="+", default=DEFAULT_VARIANTS,
                            help="Qwen2.5 checkpoint variants to evaluate")
    generation.add_argument("--batch-size", type=int, default=None, metavar="N",
                            help="Positive generation batch size (auto: original 16/4 schedule)")
    generation.add_argument("--check-only", action="store_true", default=False,
                            help="Verify inputs and count saved completions")
    generation.add_argument("--allow-download", action="store_true", default=False,
                            help="Download a missing pinned baseline checkpoint")
    generation.add_argument("--baseline-checkpoint", type=Path, default=None, metavar="DIR",
                            help="Local baseline override for the pinned Qwen/Qwen2.5-3B")
    generation.add_argument("--baseline-1-5b-checkpoint", type=Path, default=None, metavar="DIR",
                            help="Local baseline override for the pinned Qwen/Qwen2.5-1.5B")
    generation.add_argument("--vocab-checkpoint", type=Path, default=None, metavar="DIR",
                            help="Local vocab_only checkpoint (auto: runs/Qwen/Qwen2.5-3B/vocab-only-checkpoint)")
    generation.add_argument("--joint-checkpoint", type=Path, default=None, metavar="DIR",
                            help="Local joint_1536_broad checkpoint (auto: find the sole matching surgery run)")
    generation.add_argument("--mbpp-joint-checkpoint", type=Path, default=None, metavar="DIR",
                            help="Local joint_checkpoint directory required for joint_1536_mbpp_compute")

    scoring = stages.add_parser("score", help="Score existing generations").add_subparsers(required=True)
    for name, suite in (("evalplus", evalplus), ("cruxeval", cruxeval), ("humaneval-xl", humaneval_xl)):
        suite.add_score_arguments(scoring.add_parser(name))
    reports = stages.add_parser("report", help="Build a report from saved scores").add_subparsers(required=True)
    report.add_report_arguments(reports.add_parser("core"))
    xl_report.add_report_arguments(reports.add_parser("xl"))

    args = parser.parse_args(argv)
    stage = args.stage
    if stage == "prepare":
        prepare_data()
        evalplus.build_image(evalplus.DEFAULT_IMAGE)
        subprocess.run(["docker", "pull", cruxeval.DEFAULT_IMAGE], check=True)
    elif stage == "prepare-data":
        prepare_data(args.dataset, args.run_dir, args.archive_dir, args.offline)
    elif stage == "generate":
        if args.batch_size is not None and args.batch_size < 1:
            generation.error("--batch-size must be positive")
        options = vars(args).copy()
        del options["stage"]
        generate(**options)
    elif stage in ("score", "report"):
        args.action(args)
    elif stage == "calibrate":
        calibrate()
    else:
        try:
            selected_comparison(args.variants)
        except ValueError as exc:
            parser.error(str(exc))
        if stage == "check":
            check(args.variants)
            return
        if stage == "all" and MBPP_JOINT in args.variants:
            calibrate()
        if stage in ("all", "core"):
            benchmark(args.variants, xl=False)
        if stage in ("all", "xl"):
            benchmark(args.variants, xl=True)


r"""
# PowerShell
python -m neuron_ripper.experiments.code_benchmarks.runner core `
    --variants baseline joint_1536_mbpp_compute

# Bash
python -m neuron_ripper.experiments.code_benchmarks.runner core \
    --variants baseline joint_1536_mbpp_compute
"""
if __name__ == "__main__":
    main()
