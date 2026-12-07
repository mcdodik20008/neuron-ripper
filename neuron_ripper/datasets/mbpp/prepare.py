"""Prepare 128 tested Google MBPP training examples for FFN activation calibration."""

import argparse
import ast
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from neuron_ripper.experiments.code_benchmarks.cruxeval import verify, write_atomic
from neuron_ripper.storage import PROJECT_ROOT

from . import DATASET_ID, REVISION, SOURCE_SHA256, TARGET_COUNT
from .checks import DEFAULT_IMAGE, audit_candidates


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs/calibration/mbpp-train"
SOURCE_FILE = "train-00000-of-00001.parquet"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/full/{SOURCE_FILE}"
SPLIT_DOCUMENTATION = "https://github.com/google-research/google-research/blob/f46ca8374b4cddef97ca4208ad986049d74d296a/mbpp/README.md"
TRAIN_IDS = range(601, 975)
SELECTION_SEED = "neuron-ripper/google-mbpp-train/v1"


def train_rows(output_dir: Path, *, offline: bool) -> list[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache = output_dir / "source" / SOURCE_FILE
    if cache.is_file():
        payload = cache.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f"Missing Google MBPP full/train cache: {cache}")
        with urlopen(SOURCE_URL, timeout=60) as response:
            payload = response.read()
        verify(payload, SOURCE_SHA256, SOURCE_URL)
        write_atomic(cache, payload)
    verify(payload, SOURCE_SHA256, str(cache))
    rows = pq.read_table(pa.BufferReader(payload)).to_pylist()
    if sorted(row["task_id"] for row in rows) != list(TRAIN_IDS):
        raise ValueError("Expected exactly the official MBPP training IDs 601 through 974")
    return rows


def program_profile(code: str) -> tuple[str, bool]:
    tree = ast.parse(code)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    calls = [(fn.name, n.func.id) for fn in functions for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    nodes = list(ast.walk(tree))
    compound = (ast.ClassDef, ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Pass)
    lines = {n.lineno for fn in functions for n in ast.walk(fn) if isinstance(n, ast.stmt)
             and not isinstance(n, compound)
             and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))}
    loops = [n for n in nodes if isinstance(n, (ast.For, ast.While))]
    if any(name == called for name, called in calls):
        family = "recursion"
    elif any(any(inner is not loop and isinstance(inner, (ast.For, ast.While)) for inner in ast.walk(loop))
             for loop in loops):
        family = "nested_loops"
    elif any(isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for n in nodes):
        family = "comprehension"
    elif loops:
        family = "loop"
    elif any(isinstance(n, (ast.If, ast.IfExp)) for n in nodes):
        family = "conditional"
    elif any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes):
        family = "library_call"
    else:
        family = "straight_line"
    return family, len(lines) < 2


def choose_examples(eligible: list[dict], count: int) -> tuple[list[dict], dict]:
    if len(eligible) < count:
        raise ValueError(f"Only {len(eligible)} eligible references remain; {count} requested")
    groups = defaultdict(list)
    profiles = {}
    for row in eligible:
        key = row["task_id"]
        family, short = program_profile(row["code"])
        profiles[key] = (family, short)
        rank = hashlib.sha256(f"{SELECTION_SEED}:{key}".encode("ascii")).hexdigest()
        groups[short, family].append((rank, key, row))
    selected = []
    for short in (False, True):
        queues = [deque(sorted(group)) for (is_short, _), group in sorted(groups.items()) if is_short == short]
        while len(selected) < count and any(queues):
            for queue in queues:
                if queue and len(selected) < count:
                    selected.append(queue.popleft()[2])
    selected.sort(key=lambda row: row["task_id"])
    chosen = {row["task_id"] for row in selected}
    exclusions = [
        {"task_id": key, "reason": "one_line_deprioritized" if short else "diversity_quota", "family": family}
        for key, (family, short) in sorted(profiles.items()) if key not in chosen
    ]
    return selected, {
        "seed": SELECTION_SEED,
        "method": "Prefer functions with at least two distinct executable statement lines. Round-robin across AST families in lexical order, ranked within a family by SHA-256(seed:integer task ID). Serialize the selected examples in increasing task ID order.",
        "eligible_by_family": dict(sorted(Counter(family for family, _ in profiles.values()).items())),
        "selected_by_family": dict(sorted(Counter(profiles[key][0] for key in chosen).items())),
        "selected_one_line": sum(profiles[key][1] for key in chosen),
        "exclusions": exclusions,
    }


def prepare(output_dir: Path, *, code_bench_dir: Path, xl_dir: Path, image: str, offline: bool) -> dict:
    rows = train_rows(output_dir, offline=offline)
    eligible, audit = audit_candidates(rows, code_bench_dir=code_bench_dir, xl_dir=xl_dir, image=image)
    selected, selection = choose_examples(eligible, TARGET_COUNT)
    pairs = []
    for row in selected:
        prompt = "".join(f"# {line.strip()}\n" for line in row["text"].splitlines() if line.strip())
        solution = row["code"].replace("\r\n", "\n").replace("\r", "\n")
        if not prompt or not solution.strip():
            raise ValueError(f"MBPP/{row['task_id']} has an empty condition or reference")
        ast.parse(prompt + solution)
        pairs.append({"task_id": f"Mbpp/{row['task_id']}", "prompt": prompt, "solution": solution})
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "source": DATASET_ID,
        "revision": REVISION,
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "config": "full",
        "split": "train",
        "split_documentation": SPLIT_DOCUMENTATION,
        "source_task_id_range": [TRAIN_IDS.start, TRAIN_IDS.stop - 1],
        "license": "CC-BY-4.0",
        "attribution": "Mostly Basic Python Problems (MBPP), Google Research, Austin et al., Program Synthesis with Large Language Models (2021).",
        "transformation": "Prefix each nonblank, trimmed condition line with '# ' and end it with LF. Preserve the full published Python reference, normalizing CRLF/CR to LF. Published unit tests and their setup are used by the audit only.",
        "count": len(pairs),
        "pairs_sha256": hashlib.sha256(payload).hexdigest(),
        "selected_ids": [row["task_id"] for row in pairs],
        "audit": audit,
        "selection": selection,
    }
    write_atomic(output_dir / "pairs.jsonl", payload)
    write_atomic(output_dir / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--code-bench-dir", type=Path, default=PROJECT_ROOT / "runs/code-bench-3b")
    parser.add_argument("--xl-dir", type=Path, default=PROJECT_ROOT / "runs/humaneval-xl-3b")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Local Docker image used to test Python references")
    parser.add_argument("--offline", action="store_true", help="Require a previously downloaded, verified MBPP train file")
    args = parser.parse_args()
    manifest = prepare(args.output_dir, code_bench_dir=args.code_bench_dir, xl_dir=args.xl_dir,
                       image=args.image, offline=args.offline)
    print(f"Prepared {manifest['count']}/{manifest['audit']['counts']['input']} MBPP training tasks "
          f"in {args.output_dir} (pairs SHA-256 {manifest['pairs_sha256']})")


# python -m neuron_ripper.datasets.mbpp.prepare
if __name__ == "__main__":
    main()
