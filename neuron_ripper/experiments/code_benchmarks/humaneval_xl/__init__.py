"""Prepare paired English/Russian HumanEval-XL tasks and score Python completions in Docker."""

import ast
import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from urllib.request import urlopen

from neuron_ripper.storage import PROJECT_ROOT

from .. import DEFAULT_VARIANTS, SUPPORTED_VARIANTS
from ..cruxeval import DEFAULT_IMAGE, docker_image_id, jsonl_rows, reusable_scores, verify, write_atomic


DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "humaneval-xl-3b"
REPOSITORY = "https://github.com/floatai/HumanEval-XL"
REVISION = "1e9301f6cfc2d3481a7f7e44569982285238ac99"
RAW_URL = f"https://raw.githubusercontent.com/floatai/HumanEval-XL/{REVISION}"
TASK_COUNT = 80
LANGUAGES = {"en": "English", "ru": "Russian"}
MANIFEST_PATH = "data/humaneval_xl_metadata.json"
SOURCES = {
    "data/python/English.jsonl": (
        "data/humaneval_xl_source/English.jsonl",
        "2dd30a506019dc197fee7b94c367c469f46b95906c0842836a16f1f9acf4eeaa",
    ),
    "data/python/Russian.jsonl": (
        "data/humaneval_xl_source/Russian.jsonl",
        "e754236c0b7f1c095c3db708928051ce32a38609711a74c75cae9c881ee6d4f0",
    ),
    "LICENSE": (
        "data/humaneval_xl_source/LICENSE",
        "0d619f4046a3bacf6757484afbd593332f1ab4c395a44bc17db9576200ffb9b3",
    ),
    "mxeval/mxeval/execution.py": (
        "upstream/humaneval_xl_execution.py",
        "43cf020c7e55e76a1bcc576d2613a002947c40df4e22186abb59f15909599851",
    ),
}
TASKS = tuple(f"humaneval_xl_{lang}" for lang in LANGUAGES)
EXECUTOR_PATH, EXECUTOR_HASH = SOURCES["mxeval/mxeval/execution.py"]
WORKER = Path(__file__).resolve().with_name("worker.py")


def load_sources(root: Path, *, offline: bool) -> dict[str, bytes]:
    sources = {}
    for upstream, (cache, checksum) in SOURCES.items():
        path = root / cache
        if path.is_file():
            contents = path.read_bytes()
        else:
            if offline:
                raise FileNotFoundError(f"Missing HumanEval-XL cache file: {path}")
            with urlopen(f"{RAW_URL}/{upstream}", timeout=60) as response:
                contents = response.read()
            verify(contents, checksum, upstream)
            write_atomic(path, contents, public_source=True)
        verify(contents, checksum, str(path))
        sources[upstream] = contents
    return sources


def prompt_structure(row: dict) -> str:
    # python/52 places an import before its description. It is still a string expression.
    tree = ast.parse(row["prompt"])
    if not any(isinstance(node, ast.FunctionDef) and node.name == row["entry_point"] for node in tree.body):
        raise ValueError(f"{row['task_id']}: entry point is missing from the prompt")
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            node.value.value = ""
    return ast.dump(tree)


def validate_pairs(rows: dict[str, list[dict]]) -> list[str]:
    ids = [f"python/{i}" for i in range(TASK_COUNT)]
    for code, language in LANGUAGES.items():
        if [row["task_id"] for row in rows[code]] != ids:
            raise ValueError(f"{language}: expected the {TASK_COUNT} official IDs in order, exactly once")
        for row in rows[code]:
            if row["language"] != "python" or row["natural_language"] != language:
                raise ValueError(f"{row['task_id']}: incorrect programming or natural-language label")
            for field in ("prompt", "test", "entry_point", "canonical_solution", "description"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{row['task_id']}: missing {field} in the {language} record")
    for english, russian in zip(rows["en"], rows["ru"], strict=True):
        for field in ("entry_point", "test", "canonical_solution"):
            if english[field] != russian[field]:
                raise ValueError(f"{english['task_id']}: EN/RU differ in {field}")
        if prompt_structure(english) != prompt_structure(russian):
            raise ValueError(f"{english['task_id']}: EN/RU prompts contain different Python code")
    return ids


def artifacts(sources: dict[str, bytes]) -> tuple[dict[str, bytes], dict]:
    rows = {
        code: [json.loads(line) for line in sources[f"data/python/{language}.jsonl"].splitlines()]
        for code, language in LANGUAGES.items()
    }
    ids = validate_pairs(rows)
    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "pairs": len(ids),
        "pair_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest(),
        "sources": {
            upstream: {"url": f"{RAW_URL}/{upstream}", "path": cache, "sha256": checksum}
            for upstream, (cache, checksum) in SOURCES.items()
        },
        "languages": {},
    }
    outputs = {}
    for code, language in LANGUAGES.items():
        upstream = f"data/python/{language}.jsonl"
        prompts_file = f"data/humaneval_xl_{code}.jsonl"
        tasks_file = f"data/humaneval_xl_{code}_tasks.jsonl"
        prompt_lines = [json.dumps({"task_id": r["task_id"], "prompt": r["prompt"]}, ensure_ascii=False) for r in rows[code]]
        outputs[prompts_file] = ("\n".join(prompt_lines) + "\n").encode("utf-8")
        outputs[tasks_file] = sources[upstream]
        manifest["languages"][code] = {
            "natural_language": language,
            "source_sha256": SOURCES[upstream][1],
            "tasks_file": tasks_file,
            "tasks_sha256": hashlib.sha256(outputs[tasks_file]).hexdigest(),
            "prompts_file": prompts_file,
            "prompts_sha256": hashlib.sha256(outputs[prompts_file]).hexdigest(),
        }
    return outputs, manifest


def prepare(run_dir: Path, *, offline: bool = False) -> dict:
    outputs, manifest = artifacts(load_sources(run_dir, offline=offline))
    for name, payload in outputs.items():
        write_atomic(run_dir / name, payload)
    write_atomic(run_dir / MANIFEST_PATH, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def verify_prepared(run_dir: Path) -> dict:
    """Reconstruct expected artifacts from the pinned local sources, without network or writes."""
    outputs, expected = artifacts(load_sources(run_dir, offline=True))
    for name, payload in outputs.items():
        if (run_dir / name).read_bytes() != payload:
            raise ValueError(f"{run_dir / name}: prepared data does not match the official HumanEval-XL source")
    if json.loads((run_dir / MANIFEST_PATH).read_bytes()) != expected:
        raise ValueError(f"{run_dir / MANIFEST_PATH}: invalid HumanEval-XL manifest")
    return expected


def build_inputs(problems, generations):
    by_id = {row["task_id"]: row for row in generations}
    ids = {problem["task_id"] for problem in problems}
    if len(ids) != len(problems) or len(by_id) != len(generations) or by_id.keys() != ids:
        raise ValueError("Expected exactly one completion for every task ID")
    inputs = []
    for problem in problems:
        row = by_id[problem["task_id"]]
        completion = row.get("completion")
        if not isinstance(completion, str):
            raise ValueError(f"{problem['task_id']}: expected a string completion")
        if "solution" in row and row["solution"] != problem["prompt"] + completion:
            raise ValueError(f"{problem['task_id']}: saved solution does not match the localized prompt")
        # mxeval concatenates the original prompt, this exact suffix and the tests.
        official_problem = {key: problem[key] for key in ("task_id", "entry_point", "prompt", "test")}
        inputs.append({"problem": official_problem, "completion": completion})
    return inputs


def score_in_docker(inputs, executor: Path, image: str):
    if hashlib.sha256(executor.read_bytes()).hexdigest() != EXECUTOR_HASH:
        raise ValueError(f"{executor}: unexpected HumanEval-XL executor SHA-256")
    image_id = docker_image_id(image)
    name = f"neuron-ripper-humaneval-xl-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "-i", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--memory=1g", "--memory-swap=1g", "--cpus=1.5", "--pids-limit=64",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777", "--workdir=/tmp",
        "--mount", f"type=bind,source={WORKER},target=/scorer/worker.py,readonly",
        "--mount", f"type=bind,source={executor.resolve()},target=/scorer/humaneval_xl_execution.py,readonly",
        "--entrypoint=python3", image_id, "-B", "/scorer/worker.py",
    ]
    payload = "".join(json.dumps(item) + "\n" for item in inputs)
    try:
        proc = subprocess.run(command, input=payload, capture_output=True, encoding="utf-8",
                              timeout=60 + 20 * len(inputs), check=False)
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as interrupted:
        try:
            subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as cleanup_error:
            interrupted.add_note(f"Could not confirm removal of {name}: {cleanup_error}")
        raise
    if proc.returncode:
        raise RuntimeError(f"HumanEval-XL Docker scorer failed ({proc.returncode}): {proc.stderr[-4000:]}")
    scores = [json.loads(line) for line in proc.stdout.splitlines()]
    if ([row.get("task_id") for row in scores] != [item["problem"]["task_id"] for item in inputs]
            or any(type(row.get("passed")) is not bool or not isinstance(row.get("result"), str) for row in scores)):
        raise ValueError("Incomplete or unexpected HumanEval-XL scorer output")
    return scores, image_id


def smoke_test(executor: Path, image: str):
    # These are local fixtures, unrelated to the 80 official tasks.
    cases = [("en", "Return the argument plus one.", "    return x + 1", True),
             ("ru", "Верните аргумент плюс один.", "    return x", False),
             ("syntax", "Return the argument plus one.", "    return (", False)]
    problems = [{"task_id": key, "entry_point": "increment",
                 "prompt": f'def increment(x):\n    """{description}"""\n',
                 "test": "def check(candidate):\n    assert candidate(2) == 3"}
                for key, description, _, _ in cases]
    generations = [{"task_id": key, "completion": answer} for key, _, answer, _ in cases]
    scores, _ = score_in_docker(build_inputs(problems, generations), executor, image)
    if [row["passed"] for row in scores] != [passed for _, _, _, passed in cases]:
        raise RuntimeError(f"Unexpected synthetic control results: {scores}")
    print("HumanEval-XL synthetic controls: correct function passed; wrong and invalid functions failed")


def score_series(run_dir: Path, task: str, variant: str, metadata: dict, image: str, resume: bool = False):
    lang = task.rsplit("_", 1)[1]
    source = metadata["languages"][lang]
    problems = (run_dir / "data" / f"{task}_tasks.jsonl").read_bytes()
    prompts = (run_dir / "data" / f"{task}.jsonl").read_bytes()
    tasks_hash = hashlib.sha256(problems).hexdigest()
    prompt_hash = hashlib.sha256(prompts).hexdigest()
    if (source["tasks_sha256"], source["prompts_sha256"]) != (tasks_hash, prompt_hash):
        raise ValueError(f"{task}: prepared problem or prompt fingerprint changed")
    docs = jsonl_rows(problems)
    if jsonl_rows(prompts) != [{"task_id": doc["task_id"], "prompt": doc["prompt"]} for doc in docs]:
        raise ValueError(f"{task}: prompts differ between generation and scoring inputs")
    path = run_dir / "generations" / task / f"{variant}.jsonl"
    marker = json.loads(path.with_suffix(".done").read_bytes())
    if (marker["task"], marker["rows"], marker["dataset_sha256"]) != (task, len(docs), prompt_hash):
        raise ValueError(f"{path}: completion marker does not match the localized dataset")
    generation_bytes = path.read_bytes()
    inputs = build_inputs(docs, jsonl_rows(generation_bytes))
    result = {
        "task": task, "variant": variant, "revision": metadata["revision"],
        "checkpoint_sha256": marker["checkpoint_sha256"],
        "dataset_sha256": prompt_hash, "tasks_sha256": tasks_hash, "executor_sha256": EXECUTOR_HASH,
        "generation_sha256": hashlib.sha256(generation_bytes).hexdigest(),
        "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        "image": image, "timeout_seconds": 15,
    }
    score_path = run_dir / "scores" / task / f"{variant}.jsonl"
    if resume and score_path.is_file():
        expected = dict(result, image_id=docker_image_id(image))
        if reusable_scores(score_path, [doc["task_id"] for doc in docs], expected):
            print(f"{task}/{variant}: verified existing scores", flush=True)
            return
    scores, image_id = score_in_docker(inputs, run_dir / EXECUTOR_PATH, image)
    output = "".join(json.dumps(row) + "\n" for row in scores).encode()
    passed = sum(row["passed"] for row in scores)
    result.update(scores_sha256=hashlib.sha256(output).hexdigest(), image_id=image_id,
                  total=len(scores), passed=passed)
    write_atomic(score_path, output)
    write_atomic(score_path.with_suffix(".metadata.json"), (json.dumps(result, indent=2) + "\n").encode())
    print(f"{task}/{variant}: {passed}/{len(scores)}")


def score_run(run_dir, variants, *, tasks=TASKS, image=DEFAULT_IMAGE, resume=True):
    metadata = verify_prepared(run_dir)
    for task in tasks:
        for variant in variants:
            score_series(run_dir, task, variant, metadata, image, resume)


def add_score_arguments(parser):
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, metavar="DIR",
                        help="Directory holding prepared data, generations and scores")
    parser.add_argument("--task", action="append", choices=TASKS, default=None,
                        help="Repeat to select languages. Omit to score English and Russian")
    parser.add_argument("--variant", action="append", choices=SUPPORTED_VARIANTS, default=None,
                        help=f"Repeat to select models. Omit to score {', '.join(DEFAULT_VARIANTS)}")
    parser.add_argument("--image", default=DEFAULT_IMAGE, metavar="IMAGE", help="Locally available Linux Python image")
    parser.add_argument("--smoke", action="store_true", default=False, help="Run three synthetic controls only")
    parser.add_argument("--resume", action="store_true", default=False, help="Reuse complete scores with matching provenance")
    parser.set_defaults(action=_score_from_args)


def _score_from_args(args):
    run_dir = args.run_dir.resolve()
    if args.smoke:
        smoke_test(run_dir / EXECUTOR_PATH, args.image)
    else:
        score_run(run_dir, args.variant or DEFAULT_VARIANTS, tasks=args.task or TASKS, image=args.image,
                  resume=args.resume)
