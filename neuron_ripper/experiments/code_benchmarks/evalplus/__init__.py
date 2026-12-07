"""Prepare HumanEval+ and MBPP+ and score completions with the pinned EvalPlus evaluator."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from neuron_ripper.storage import PROJECT_ROOT

from .. import DEFAULT_VARIANTS, SUPPORTED_VARIANTS


DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "code-bench-3b"
HERE = Path(__file__).resolve().parent
COMMIT = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
DEFAULT_IMAGE = "neuron-ripper/evalplus:26d6d00b"


@dataclass(frozen=True)
class Release:
    name: str
    version: str
    count: int
    sha256: str

    @property
    def filename(self):
        return f"{self.name}-{self.version}.jsonl.gz"

    @property
    def url(self):
        return f"https://github.com/evalplus/{self.name.lower()}_release/releases/download/{self.version}/{self.name}.jsonl.gz"


RELEASES = {
    "humaneval_plus": Release("HumanEvalPlus", "v0.1.10", 164,
                              "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    "mbpp_plus": Release("MbppPlus", "v0.2.0", 378,
                         "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
}


def atomic_write(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(payload)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def archive_bytes(release, data, archive_dir, offline):
    path = data / release.filename
    source = path if path.is_file() or archive_dir is None else archive_dir / release.filename
    if source.is_file():
        payload = source.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f"Offline mode requires the release archive {source}")
        with urllib.request.urlopen(release.url, timeout=90) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != release.sha256:
        raise ValueError(f"{release.filename} does not match the pinned SHA-256")
    if not path.is_file():
        atomic_write(path, payload)
    return payload


def prepare(run_dir, archive_dir, offline):
    data = run_dir / "data"
    data.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for task, release in RELEASES.items():
        raw = gzip.decompress(archive_bytes(release, data, archive_dir, offline))
        problems = [json.loads(line) for line in raw.splitlines()]
        if len(problems) != release.count or len({p["task_id"] for p in problems}) != release.count:
            raise ValueError(f"Invalid task count or duplicate IDs in {release.filename}")

        rows = []
        for problem in problems:
            row = {key: problem[key] for key in ("task_id", "entry_point", "prompt")}
            row["prompt"] = row["prompt"].strip() + "\n"
            rows.append(json.dumps(row, ensure_ascii=False))
        prompts = ("\n".join(rows) + "\n").encode("utf-8")
        atomic_write(data / f"{task}.jsonl", prompts)
        metadata[task] = {
            "version": release.version,
            "count": release.count,
            "url": release.url,
            "archive_sha256": release.sha256,
            "jsonl_sha256": hashlib.sha256(raw).hexdigest(),
            "prompts_sha256": hashlib.sha256(prompts).hexdigest(),
            "transformation": "Official base completion prompt, task.prompt.strip() + newline, zero-shot",
        }
        print(f"{task}: {release.count} prompts")
    atomic_write(data / "evalplus_metadata.json", (json.dumps(metadata, indent=2) + "\n").encode("utf-8"))


def readonly(path, target):
    return ["--mount", f"type=bind,source={path.resolve(strict=True)},target={target},readonly"]


def image_info(tag):
    inspect = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, text=True)
    if inspect.returncode:
        raise RuntimeError(f"Cannot inspect {tag}. Run the prepare stage first.\n{inspect.stderr.strip()}")
    info, = json.loads(inspect.stdout)
    labels = info["Config"].get("Labels") or {}
    if labels.get("org.opencontainers.image.revision") != COMMIT:
        raise ValueError(f"{tag} does not identify the required EvalPlus commit {COMMIT}")
    return info


def verified_inputs(run_dir, task, variant):
    release = RELEASES[task]
    archive = run_dir / "data" / release.filename
    compressed = archive.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != release.sha256:
        raise ValueError(f"Archive differs from the official release: {archive}")
    payload = gzip.decompress(compressed)
    ids = [json.loads(line)["task_id"] for line in payload.splitlines()]
    dataset_hash = hashlib.md5(payload).hexdigest()
    if not variant:
        return compressed, ids, dataset_hash, None
    generation = run_dir / "generations" / task / f"{variant}.jsonl"
    marker = json.loads(generation.with_suffix(".done").read_text(encoding="utf-8-sig"))
    prompts = (run_dir / "data" / f"{task}.jsonl").read_bytes()
    if (marker["task"] != task or marker["rows"] != release.count
            or marker["dataset_sha256"] != hashlib.sha256(prompts).hexdigest()):
        raise ValueError(f"Completion marker does not match the dataset: {generation}")
    return compressed, ids, dataset_hash, generation


def reusable(path, ids, provenance):
    meta = path.with_suffix(".metadata.json")
    if not path.is_file() or not meta.is_file():
        return False
    try:
        report = json.loads(meta.read_text(encoding="utf-8-sig"))
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        checksum = hashlib.sha256(raw).hexdigest()
        return (
            all(report.get(key) == value for key, value in provenance.items())
            and report.get("scores_sha256", checksum) == checksum
            and [r["task_id"] for r in rows] == ids
            and all(type(r["passed"]) is bool and r["passed"] == (r["base_status"] == r["plus_status"] == "pass") for r in rows)
            and report["total"] == len(rows) and report["passed"] == sum(r["passed"] for r in rows)
        )
    except (ValueError, KeyError, TypeError):
        return False


def container_command(image, container_name, staging_dir, task, mode):
    memory = "8g" if task == "mbpp_plus" else "3500m"
    command = [
        "docker", "run", "--rm", "--pull=never", "--name", container_name,
        "--label=neuron-ripper.code-bench=evalplus", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        f"--memory={memory}", f"--memory-swap={memory}", "--cpus=2.0", "--pids-limit=96",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=512m,mode=1777", "--workdir=/tmp",
        "--volume=/var/tmp", "--env=HOME=/tmp", "--env=XDG_CACHE_HOME=/var/tmp/cache",
        "--env=OPENBLAS_NUM_THREADS=1", "--env=MKL_NUM_THREADS=1", "--env=OMP_NUM_THREADS=1",
        "--env=PYTHONDONTWRITEBYTECODE=1", "--env=HF_HUB_OFFLINE=1",
        *readonly(staging_dir / "problems.jsonl.gz", "/inputs/problems.jsonl.gz"),
        *readonly(staging_dir / "runner.py", "/runner.py"),
    ]
    if mode == "score":
        command.extend(readonly(staging_dir / "generations.jsonl", "/inputs/generations.jsonl"))
    return command + ["--entrypoint=python3", image, "-u", "/runner.py", task.split("_")[0], mode]


def stage_inputs(staging, archive, samples=None):
    # Mount each file directly so the unprivileged container can read it even
    # when the original has mode 0600. The host staging directory is private.
    snapshots = {"problems.jsonl.gz": archive, "runner.py": (HERE / "worker.py").read_bytes()}
    if samples is not None:
        snapshots["generations.jsonl"] = samples
    for filename, payload in snapshots.items():
        staged = staging / filename
        staged.write_bytes(payload)
        staged.chmod(0o644)


def score(run_dir, image, task, mode, variant=None, resume=False):
    compressed, ids, dataset_hash, generation = verified_inputs(run_dir, task, variant)
    memory = (8 if task == "mbpp_plus" else 4) * 1024**3
    provenance = {"evalplus_commit": COMMIT, "max_memory_bytes": memory, "dataset_md5": dataset_hash}
    samples = None
    if variant:
        path = run_dir / "scores" / task / f"{variant}.jsonl"
        samples = generation.read_bytes()
        provenance["generation_sha256"] = hashlib.sha256(samples).hexdigest()
        if resume and reusable(path, ids, provenance):
            print(f"{task}/{variant}: verified existing scores", flush=True)
            return

    label = f"{task}-{variant or mode}"
    log_dir = run_dir / "tools/evalplus_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"neuron-ripper-evalplus-{uuid.uuid4().hex[:12]}"
    print(f"Starting EvalPlus {label}", flush=True)
    with tempfile.TemporaryDirectory(dir=log_dir) as directory:
        staging = Path(directory)
        stage_inputs(staging, compressed, samples)
        command = container_command(image["Id"], name, staging, task, mode)
        with tempfile.NamedTemporaryFile(mode="wb", prefix=label + "-", suffix=".log", dir=log_dir, delete=False) as out:
            temp_log = Path(out.name)
            try:
                subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
            except KeyboardInterrupt:
                subprocess.run(["docker", "stop", "-t", "1", name], capture_output=True)
                raise
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"EvalPlus exited with status {exc.returncode}; see {temp_log}") from exc
    log_path = log_dir / f"{label}.log"
    os.replace(temp_log, log_path)
    report_lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if line.startswith("EVALPLUS_REPORT=")]
    if len(report_lines) != 1:
        raise RuntimeError(f"Expected a single scorer report in {log_path}")
    report = json.loads(report_lines[0].removeprefix("EVALPLUS_REPORT="))
    rows = report.pop("scores")
    expected_ids = ids[:2] if mode == "smoke" else ids
    if [r["task_id"] for r in rows] != expected_ids or any(type(r["passed"]) is not bool for r in rows):
        raise ValueError("The scorer returned incomplete or invalid results")
    if (report["evalplus_commit"] != COMMIT or report["max_memory_bytes"] != memory
            or (mode != "smoke" and report["dataset_md5"] != dataset_hash)):
        raise ValueError("The scorer used unexpected source, data or memory limits")
    report.update(image_id=image["Id"], image_digest=next(iter(image.get("RepoDigests") or []), image["Id"]),
                  passed=sum(r["passed"] for r in rows), total=len(rows))
    if variant:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
        report.update(provenance, scores_sha256=hashlib.sha256(payload).hexdigest())
        atomic_write(path, payload)
        meta = path.with_suffix(".metadata.json")
    else:
        report["rejected"] = [r["task_id"] for r in rows if not r["passed"]]
        meta = log_path.with_suffix(".metadata.json")
    atomic_write(meta, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"{label}: {report['passed']}/{report['total']}", flush=True)


def build_image(tag):
    subprocess.run(["docker", "build", "--file", str(HERE / "Dockerfile"),
                    "--tag", tag, str(HERE)], check=True)


def score_run(run_dir: Path, variants, *, image=DEFAULT_IMAGE) -> None:
    """Score each completed task/model pair, reusing verified results on resume."""
    info = image_info(image)
    pending = {(task, model) for task in RELEASES for model in variants}
    while pending:
        for task, model in sorted(pending):
            if (run_dir / "generations" / task / f"{model}.done").is_file():
                score(run_dir, info, task, "score", model, resume=True)
                pending.remove((task, model))
        if pending:
            time.sleep(20)


def add_score_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build-image", action="store_true", default=False, help="Build and import-check the pinned Linux image")
    group.add_argument("--watch", action="store_true", default=False, help="Wait for both datasets for selected variants")
    group.add_argument("--task", choices=RELEASES, default=None, help="Score one dataset with exactly one --variant")
    group.add_argument("--smoke", action="store_true", default=False, help="Score one correct and one incorrect solution per dataset")
    group.add_argument("--gold", action="store_true", default=False, help="Score all canonical solutions after official sanitization")
    group.add_argument("--gold-raw", action="store_true", default=False, help="Score all canonical solutions before sanitization")
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, action="append", default=None,
                        help=f"Repeat to select models for --watch. Omit with --watch to score {', '.join(DEFAULT_VARIANTS)}")
    parser.add_argument("--control-dataset", choices=RELEASES, default=None, help="Limit a control run to one dataset")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, metavar="DIR",
                        help="Directory holding prepared data, generations and scores")
    parser.add_argument("--image", default=DEFAULT_IMAGE, metavar="IMAGE", help="EvalPlus Docker image")
    parser.set_defaults(action=_score_from_args, score_parser=parser)


def _score_from_args(args):
    if args.task and len(args.variant or ()) != 1:
        args.score_parser.error("--task requires exactly one --variant")
    if args.variant and not (args.task or args.watch):
        args.score_parser.error("--variant requires --task or --watch")
    if args.control_dataset and not (args.gold or args.gold_raw or args.smoke):
        args.score_parser.error("--control-dataset requires a control run")
    if args.build_image:
        build_image(args.image)
        return
    if args.watch:
        score_run(args.run_dir, args.variant or DEFAULT_VARIANTS, image=args.image)
        return
    image = image_info(args.image)
    if args.task:
        score(args.run_dir, image, args.task, "score", args.variant[0])
    else:
        mode = "gold" if args.gold else "gold_raw" if args.gold_raw else "smoke"
        for task in ([args.control_dataset] if args.control_dataset else RELEASES):
            score(args.run_dir, image, task, mode)
