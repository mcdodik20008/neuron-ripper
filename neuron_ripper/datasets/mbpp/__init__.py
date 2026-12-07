"""Load the prepared Google MBPP training split used for Python FFN calibration."""

import hashlib
import json
import re
from pathlib import Path

from neuron_ripper.storage import PROJECT_ROOT

DATASET_ID = "google-research-datasets/mbpp"
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
SOURCE_SHA256 = "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "data" / "calibration" / "mbpp-train"
TARGET_COUNT = 128


def load_mbpp_calibration(directory: Path = DEFAULT_CALIBRATION_DIR) -> tuple[tuple[tuple[str, str], ...], dict]:
    """Verify provenance, pair bytes and ordered task IDs before exposing any calibration text."""
    manifest_path = directory / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: expected a JSON object")
    expected = {
        "schema_version": 1, "source": DATASET_ID, "revision": REVISION, "config": "full", "split": "train",
        "source_sha256": SOURCE_SHA256, "count": TARGET_COUNT,
    }
    for key, value in expected.items():
        if type(manifest.get(key)) is not type(value) or manifest[key] != value:
            raise ValueError(f"{manifest_path}: expected {key}={value!r}")

    pairs_path = directory / "pairs.jsonl"
    pairs_bytes = pairs_path.read_bytes()
    digest = hashlib.sha256(pairs_bytes).hexdigest()
    if manifest.get("pairs_sha256") != digest:
        raise ValueError(f"{pairs_path}: pairs_sha256 does not match the manifest")
    pairs = []
    task_ids = []
    for number, line in enumerate(pairs_bytes.splitlines(), start=1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"task_id", "prompt", "solution"}:
            raise ValueError(f"{pairs_path}:{number}: expected task_id, prompt, solution")
        task_id, prompt, solution = row["task_id"], row["prompt"], row["solution"]
        match = re.fullmatch(r"Mbpp/([1-9][0-9]{2})", task_id) if isinstance(task_id, str) else None
        if not match or not 601 <= int(match[1]) <= 974:
            raise ValueError(f"{pairs_path}:{number}: expected a full/train task_id in Mbpp/601..Mbpp/974")
        if not all(isinstance(text, str) and text.strip() for text in (prompt, solution)):
            raise ValueError(f"{pairs_path}:{number}: empty prompt or solution")
        task_ids.append(task_id)
        pairs.append((prompt, solution))
    if len(set(task_ids)) != len(task_ids):
        raise ValueError(f"{pairs_path}: duplicate task_id")
    if len(task_ids) != TARGET_COUNT or task_ids != manifest.get("selected_ids"):
        raise ValueError(f"{pairs_path}: task IDs differ from manifest count or selected_ids")
    metadata = {key: manifest[key] for key in expected}
    metadata.update(directory=str(directory.resolve()), pairs_sha256=digest,
                    manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    return tuple(pairs), metadata
