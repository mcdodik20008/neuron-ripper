"""Locations of installed weights and new runs."""

import os
import re
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _component(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]*", value) or value.endswith("."):
        raise ValueError(f"Invalid storage path component: {value!r}")
    return value


def data_root():
    """Put generated runs and local weights on a separate disk if requested."""
    location = os.environ.get("NEURON_RIPPER_HOME")
    return Path(location).expanduser().resolve() if location else PROJECT_ROOT


def weights_dir(model_id, revision):
    """Use the full Hub namespace and revision so installed snapshots can coexist."""
    parts = model_id.split("/")
    return data_root().joinpath("weights", *(_component(part) for part in parts), _component(revision))


def default_run_dir(model, experiment):
    """Locate a new run; callers publish results only after the experiment succeeds."""
    path = Path(model).expanduser()
    if path.is_dir():
        resolved = path.resolve()
        weights = (data_root() / "weights").resolve()
        if resolved.is_relative_to(weights) and len(resolved.relative_to(weights).parts) >= 2:
            model_parts = resolved.relative_to(weights).parts[:-1]
        else:
            name = re.sub(r"[^\w.-]+", "-", resolved.name).strip(".-") or "model"
            model_parts = ("local", name)
    else:
        model_parts = tuple(_component(part) for part in str(model).split("/"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return data_root().joinpath("runs", *model_parts, _component(experiment), stamp)
