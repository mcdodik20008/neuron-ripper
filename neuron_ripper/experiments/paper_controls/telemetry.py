"""Compute generated token lengths, stop reasons, and tok/s throughput from saved generations."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from .benchmark import REFERENCES, resources
from .results import SUITES
from neuron_ripper.experiments.code_benchmarks.cruxeval import jsonl_rows
from neuron_ripper.storage import PROJECT_ROOT

BASE_TOKENIZER = PROJECT_ROOT / "weights/Qwen/Qwen2.5-7B/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json"
COMPACT_TOKENIZER = PROJECT_ROOT / "runs/wifv-3070/tokenizer/tokenizer.json"


def _load_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    return tok


def analyze_run(work: Path, label: str, tokenizer_path: Path) -> dict:
    """Analyze token lengths, stop reasons, and effective tok/s for a finished generation run."""
    tok = _load_tokenizer(tokenizer_path)
    code_dir = work / "code"
    suites_report = {}
    all_lengths: list[int] = []
    all_stops: Counter[str] = Counter(eos=0, text_stop=0, length=0)
    total_seconds = 0
    complete_timing = True

    ref_suites = {}
    if label in ("matched_base", "matched_compute"):
        ref_key = "base" if label == "matched_base" else "compute"
        ref_suites = json.loads((REFERENCES / "matched-gptq/report.json").read_bytes())["models"][ref_key]["generation"]["suites"]

    for suite in SUITES:
        gen_path = code_dir / "generations" / suite / f"{label}.jsonl"
        rows = jsonl_rows(gen_path.read_bytes())
        lengths = [len(tok.encode(r.get("raw_completion", r["completion"]), add_special_tokens=False).ids) for r in rows]
        stops = Counter(eos=0, text_stop=0, length=0)
        stops.update(r["stop_reason"] for r in rows)
        res = resources(gen_path, len(rows))
        sec = res.get("generation_seconds") if res.get("complete_timing") else ref_suites.get(suite, {}).get("seconds")
        if sec is None:
            complete_timing = False
        else:
            total_seconds += sec
        suites_report[suite] = {
            "prompts": len(rows),
            "total_tokens": sum(lengths),
            "mean_tokens": round(sum(lengths) / len(lengths), 2),
            "median_tokens": float(median(lengths)),
            "max_tokens": max(lengths),
            "stop_reasons": dict(stops),
            "generation_seconds": sec,
            "tokens_per_second": round(sum(lengths) / sec, 2) if sec else None,
        }
        all_lengths.extend(lengths)
        all_stops.update(stops)

    total_tokens = sum(all_lengths)
    return {
        "label": label,
        "work_dir": str(work.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "prompts": len(all_lengths),
        "total_tokens": total_tokens,
        "mean_tokens": round(total_tokens / len(all_lengths), 2),
        "median_tokens": float(median(all_lengths)),
        "stop_reasons": dict(all_stops),
        "generation_seconds": total_seconds if complete_timing else None,
        "tokens_per_second": round(total_tokens / total_seconds, 2) if complete_timing and total_seconds else None,
        "suites": suites_report,
    }


def collect_all() -> dict:
    """Collect telemetry for all available completed 3070 generation runs."""
    candidates = [
        ("matched_base", PROJECT_ROOT / "runs/gptq-matched-3070", BASE_TOKENIZER),
        ("matched_compute", PROJECT_ROOT / "runs/gptq-matched-3070", COMPACT_TOKENIZER),
        ("channel_wifv", PROJECT_ROOT / "runs/wifv-3070", COMPACT_TOKENIZER),
        ("channel_mixed", PROJECT_ROOT / "runs/mixed-cal-3070", COMPACT_TOKENIZER),
        ("matched_vocab", PROJECT_ROOT / "runs/vocab-only-3070", COMPACT_TOKENIZER),
    ]
    runs = {}
    for label, work, tok_path in candidates:
        if all((work / "code/generations" / s / f"{label}.jsonl").is_file() for s in SUITES):
            runs[label] = analyze_run(work, label, tok_path)
    out_path = REFERENCES / "matched-gptq/generation-length.json"
    out_path.write_bytes((json.dumps({"runs": runs}, indent=2) + "\n").encode("utf-8"))
    return runs


if __name__ == "__main__":
    data = collect_all()
    for label, entry in data.items():
        print(
            f"{label}: {entry['total_tokens']} tokens, mean={entry['mean_tokens']}, "
            f"median={entry['median_tokens']}, time={entry['generation_seconds']}s, "
            f"tok/s={entry['tokens_per_second']}, stops={entry['stop_reasons']}"
        )
