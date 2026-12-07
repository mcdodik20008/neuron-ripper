"""Prepare CRUXEval-O prompts and score predictions with its official executor."""

import argparse
import hashlib
import json
import runpy
import subprocess
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from neuron_ripper.storage import PROJECT_ROOT

from .. import DEFAULT_VARIANTS, SUPPORTED_VARIANTS


DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "code-bench-3b"
DEFAULT_IMAGE = "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
WORKER = Path(__file__).resolve().with_name("worker.py")
REVISION = "190faf16d175b5847b0af05d937872b1fb395942"
REPOSITORY = "https://github.com/facebookresearch/cruxeval"
RAW_URL = f"https://raw.githubusercontent.com/facebookresearch/cruxeval/{REVISION}"
PROMPTS_SHA256 = "bfaf27756e1c275db28b978e03e0c6be7f5411999936ad02dd82293d50d54c93"
# Each local path also matches the original experiment's cache layout.
SOURCES = {
    "LICENSE": (
        "tools/cruxeval_license.txt",
        "055ca9e3fa33562173156e02e2350ceff4089deab480b368a849b6bc04f09719",
    ),
    "data/cruxeval.jsonl": (
        "data/cruxeval_official.jsonl",
        "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
    ),
    "prompts.py": (
        "tools/cruxeval_upstream_prompts.py",
        "8e5378163b70897fcce63035f520ac35b8de333c96ee32029c83a472b17c1fca",
    ),
    "inference/tasks/output_prediction.py": (
        "tools/cruxeval_upstream_postprocess.py",
        "b48a75651d8d5982063db989dac2abb197ffff453ce7840adc59614962825020",
    ),
    "evaluation/utils_general.py": (
        "tools/cruxeval_upstream_scoring.py",
        "982613e50087c8d5bfea7e8ed954930a005545bcd5ec7409d92a2346340bbf00",
    ),
    "evaluation/utils_execute.py": (
        "tools/cruxeval_upstream_execute.py",
        "3da60293cb6d75115920acd7c890445810108334d6f787a6e6d6955aef166a2f",
    ),
}


def verify(data: bytes, expected_hash: str, name: str) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"{name}: expected SHA-256 {expected_hash}, found {actual}")


def write_atomic(path: Path, data: bytes, *, public_source: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        if public_source:
            # The scorer mounts the public upstream executor under UID 65534.
            temp_path.chmod(0o644)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def upstream_file(run_dir: Path, name: str, *, download: bool = False) -> Path:
    local_name, expected_hash = SOURCES[name]
    path = run_dir / local_name
    if path.exists():
        verify(path.read_bytes(), expected_hash, str(path))
    elif download:
        with urlopen(f"{RAW_URL}/{name}", timeout=60) as response:
            data = response.read()
        verify(data, expected_hash, name)
        write_atomic(path, data, public_source=True)
    else:
        raise FileNotFoundError(f"{path} is missing. Run python -m neuron_ripper.experiments.code_benchmarks.runner prepare-data cruxeval --run-dir \"{run_dir}\" first.")
    return path


def prepare(run_dir: Path, *, offline: bool = False) -> None:
    files = {name: upstream_file(run_dir, name, download=not offline) for name in SOURCES}
    docs = [json.loads(row) for row in files["data/cruxeval.jsonl"].read_bytes().splitlines()]
    if [doc["id"] for doc in docs] != [f"sample_{i}" for i in range(800)]:
        raise ValueError("Expected 800 official CRUXEval tasks in order")
    make_prompt = runpy.run_path(str(files["prompts.py"]))["make_direct_output_prompt"]
    lines = []
    for doc in docs:
        prompt = make_prompt((doc["code"], doc["input"]))
        lines.append(json.dumps({"task_id": doc["id"], "prompt": prompt}, ensure_ascii=False))
    prompt_data = ("\n".join(lines) + "\n").encode("utf-8")
    verify(prompt_data, PROMPTS_SHA256, "Generated two-shot CRUXEval-O prompts")
    prompt_path = run_dir / "data" / "cruxeval_o.jsonl"
    write_atomic(prompt_path, prompt_data)
    metadata = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "dataset_file": SOURCES["data/cruxeval.jsonl"][0],
        "dataset_sha256": SOURCES["data/cruxeval.jsonl"][1],
        "prompts_file": "data/cruxeval_o.jsonl",
        "prompts_sha256": PROMPTS_SHA256,
        "tasks": len(docs),
        "stop_strings": ["[/ANSWER]"],
    }
    write_atomic(prompt_path.with_name("cruxeval_metadata.json"), (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"Prepared {len(docs)} CRUXEval-O prompts in {prompt_path} (sha256 {PROMPTS_SHA256})")


def jsonl_rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def docker_image_id(image: str) -> str:
    return subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True,
    ).strip()


def reusable_scores(path: Path, ids: list[str], provenance: dict) -> bool:
    try:
        metadata = json.loads(path.with_suffix(".metadata.json").read_bytes())
        raw = path.read_bytes()
        scores = jsonl_rows(raw)
        return (
            isinstance(metadata, dict)
            and all(metadata.get(key) == value for key, value in provenance.items())
            and metadata.get("scores_sha256") == hashlib.sha256(raw).hexdigest()
            and [row["task_id"] for row in scores] == ids
            and all(type(row["passed"]) is bool for row in scores)
            and metadata.get("total") == len(ids)
            and metadata.get("passed") == sum(row["passed"] for row in scores)
        )
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def score_in_docker(documents: list[dict], generations: list[dict], executor: Path, image: str) -> list[dict]:
    ids = [row["id"] for row in documents]
    by_id = {row["task_id"]: row["completion"] for row in generations}
    if len(by_id) != len(generations) or set(by_id) != set(ids):
        raise ValueError("Completion IDs must match the benchmark exactly once")

    container_name = f"neuron-ripper-cruxeval-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "-i", "--name", container_name, "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534", "--pids-limit", "64", "--memory", "512m", "--cpus", "1.5",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m", "--workdir", "/tmp",
        "--volume", f"{WORKER}:/scorer/worker.py:ro",
        "--volume", f"{executor}:/scorer/cruxeval_upstream_execute.py:ro",
        "--entrypoint", "python3", image, "-B", "/scorer/worker.py",
    ]
    payload = "\n".join(json.dumps({**doc, "completion": by_id[doc["id"]]}) for doc in documents)
    try:
        proc = subprocess.run(command, input=payload + "\n", capture_output=True, encoding="utf-8", timeout=4200)
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as interrupted:
        try:
            subprocess.run(["docker", "rm", "--force", container_name], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as cleanup_error:
            interrupted.add_note(f"Could not confirm removal of {container_name}: {cleanup_error}")
        raise
    if proc.returncode:
        raise RuntimeError(f"Docker scorer failed ({proc.returncode})\n{proc.stderr[-4000:]}")
    scores = [json.loads(line) for line in proc.stdout.splitlines()]
    if [row["task_id"] for row in scores] != ids or any(type(row["passed"]) is not bool for row in scores):
        raise ValueError("Incomplete or unexpected scorer output")
    return scores


def check_controls(docs: list[dict], executor: Path, image: str) -> None:
    gold = [
        {"task_id": doc["id"], "completion": f"assert f({doc['input']}) == {doc['output']}\n[/ANSWER]"}
        for doc in docs
    ]
    gold_scores = score_in_docker(docs, gold, executor, image)
    wrong = [{"task_id": doc["id"], "completion": "'__deliberately_wrong__'"} for doc in docs[:3]]
    wrong_scores = score_in_docker(docs[:3], wrong, executor, image)
    if not all(row["passed"] for row in gold_scores) or any(row["passed"] for row in wrong_scores):
        raise RuntimeError(f"Unexpected control results: gold {sum(r['passed'] for r in gold_scores)}/800, negative {wrong_scores}")
    print("CRUXEval controls: 800/800 gold accepted and 3/3 incorrect assertions rejected")


def score_variant(run_dir: Path, variant: str, docs: list[dict], executor: Path, image: str, wait: bool,
                  resume: bool = False) -> None:
    inputs = run_dir / "generations" / "cruxeval_o" / f"{variant}.jsonl"
    marker_path = inputs.with_suffix(".done")
    if wait and not marker_path.is_file():
        print(f"Waiting for {variant} CRUXEval-O generations", flush=True)
        while not marker_path.is_file():
            time.sleep(10)

    marker = json.loads(marker_path.read_bytes())
    prompts = (run_dir / "data" / "cruxeval_o.jsonl").read_bytes()
    dataset_hash = hashlib.sha256(prompts).hexdigest()
    if dataset_hash != PROMPTS_SHA256:
        raise ValueError(f"{run_dir / 'data/cruxeval_o.jsonl'}: unexpected CRUXEval-O prompt fingerprint")
    if (marker.get("task"), marker.get("rows"), marker.get("dataset_sha256")) != ("cruxeval_o", 800, dataset_hash):
        raise ValueError(f"{marker_path}: completion marker does not match the prepared CRUXEval-O dataset")

    generations = inputs.read_bytes()
    metadata = {
        "revision": REVISION,
        "task": "cruxeval_o",
        "variant": variant,
        "image": image,
        "dataset_sha256": dataset_hash,
        "generation_sha256": hashlib.sha256(generations).hexdigest(),
        "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
    }
    if "checkpoint_sha256" in marker:
        metadata["checkpoint_sha256"] = marker["checkpoint_sha256"]
    path = run_dir / "scores" / "cruxeval_o" / f"{variant}.jsonl"
    if resume:
        # A caller-supplied tag can move between runs. Launch the same image we verified.
        if image != DEFAULT_IMAGE:
            image = metadata["image_id"] = docker_image_id(image)
        if reusable_scores(path, [doc["id"] for doc in docs], metadata):
            print(f"cruxeval_o/{variant}: verified existing scores", flush=True)
            return
    scores = score_in_docker(docs, jsonl_rows(generations), executor, image)
    output = "".join(json.dumps(row) + "\n" for row in scores).encode("utf-8")
    passed = sum(row["passed"] for row in scores)
    metadata.update(scores_sha256=hashlib.sha256(output).hexdigest(), passed=passed, total=len(scores))
    write_atomic(path, output)
    write_atomic(path.with_suffix(".metadata.json"), (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"{variant}: {passed}/{len(scores)}", flush=True)


def score_run(run_dir: Path, variants, *, image=DEFAULT_IMAGE, self_test=False,
              wait=False, resume=True) -> None:
    run_dir = run_dir.resolve()
    source_name, source_hash = SOURCES["data/cruxeval.jsonl"]
    source = (run_dir / source_name).read_bytes()
    verify(source, source_hash, source_name)
    docs = jsonl_rows(source)
    executor = upstream_file(run_dir, "evaluation/utils_execute.py")
    if self_test:
        check_controls(docs, executor, image)
        return
    for variant in variants:
        score_variant(run_dir, variant, docs, executor, image, wait, resume)


def add_score_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, metavar="DIR",
                        help="Directory holding prepared data, generations and scores")
    parser.add_argument("--variant", action="append", choices=SUPPORTED_VARIANTS, default=None,
                        help=f"Repeat to select models. Omit to score {', '.join(DEFAULT_VARIANTS)}")
    parser.add_argument("--image", default=DEFAULT_IMAGE, metavar="IMAGE", help="Docker image for the networkless worker")
    parser.add_argument("--self-test", action="store_true", default=False, help="Check all gold assertions and three negative controls")
    parser.add_argument("--wait", action="store_true", default=False, help="Wait for each generator completion marker")
    parser.add_argument("--resume", action="store_true", default=False, help="Reuse complete scores with matching provenance")
    parser.set_defaults(action=_score_from_args)


def _score_from_args(args):
    score_run(args.run_dir, args.variant or DEFAULT_VARIANTS, image=args.image,
              self_test=args.self_test, wait=args.wait, resume=args.resume)
