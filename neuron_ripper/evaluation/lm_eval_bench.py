"""Standard academic benchmark wrapper powered by EleutherAI lm-evaluation-harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ("BENCHMARK_PRESETS", "TaskScore", "run_lm_eval")

BENCHMARK_PRESETS: dict[str, tuple[str, ...]] = {
    "paper_core": (
        "arc_easy",
        "arc_challenge",
        "hellaswag",
        "winogrande",
        "belebele_rus_Cyrl",
    ),
    "paper_full": (
        "arc_easy",
        "arc_challenge",
        "hellaswag",
        "winogrande",
        "belebele_rus_Cyrl",
        "global_mmlu_ru",
    ),
    "russian": (
        "belebele_rus_Cyrl",
        "global_mmlu_ru",
    ),
}


@dataclass(frozen=True)
class TaskScore:
    metric_name: str
    value: float
    stderr: float | None


def run_lm_eval(
    model,
    tokenizer,
    tasks: Sequence[str],
    *,
    batch_size: int | str = "auto",
    num_fewshot: int | None = None,
    limit: int | float | None = None,
    log_samples: bool = False,
) -> dict[str, Any]:
    """Evaluate an already-loaded HF model & tokenizer via lm-evaluation-harness."""
    task_list = list(tasks)
    if not task_list:
        raise ValueError("At least one benchmark task is required")

    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ModuleNotFoundError as exc:
        if exc.name in {"lm_eval", "accelerate"}:
            raise ModuleNotFoundError(
                f"Missing required dependency '{exc.name}' for lm-eval. "
                "Install with: pip install lm-eval accelerate"
            ) from exc
        raise

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
    )

    kwargs: dict[str, Any] = {
        "model": lm,
        "tasks": task_list,
        "limit": limit,
        "log_samples": log_samples,
    }
    if num_fewshot is not None:
        kwargs["num_fewshot"] = num_fewshot

    raw = lm_eval.simple_evaluate(**kwargs)
    raw_results = raw.get("results", {})
    task_versions = raw.get("versions", {})

    scores: dict[str, dict[str, Any]] = {}
    for task in task_list:
        metrics = raw_results.get(task)
        if not isinstance(metrics, Mapping):
            continue
        parsed = _extract_primary_score(task, metrics)
        scores[task] = {
            "metric": parsed.metric_name,
            "value": parsed.value,
            "stderr": parsed.stderr,
        }

    mean_score = (
        sum(item["value"] for item in scores.values()) / len(scores)
        if scores
        else 0.0
    )

    out: dict[str, Any] = {
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        "tasks": task_list,
        "task_versions": {t: task_versions.get(t) for t in task_list},
        "limit": limit,
        "num_fewshot": num_fewshot,
        "mean_score": mean_score,
        "scores": scores,
        "raw_results": raw_results,
    }
    if log_samples and "samples" in raw:
        out["samples"] = raw["samples"]
    return out


_METRIC_PRIORITY = (
    "acc_norm,none",
    "acc,none",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
)


def _extract_primary_score(task: str, metrics: Mapping[str, Any]) -> TaskScore:
    for key in _METRIC_PRIORITY:
        val = metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            stderr_key = key.replace(",", "_stderr,")
            stderr = metrics.get(stderr_key)
            stderr_val = (
                float(stderr)
                if isinstance(stderr, (int, float)) and not isinstance(stderr, bool)
                else None
            )
            return TaskScore(
                metric_name=key.split(",", 1)[0],
                value=float(val),
                stderr=stderr_val,
            )
    raise KeyError(
        f"Could not find a known primary metric for task {task!r}. Available keys: {list(metrics)}"
    )
