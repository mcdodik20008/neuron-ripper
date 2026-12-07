"""Markdown summary renderer for standard lm-evaluation-harness benchmark runs."""

from __future__ import annotations

from pathlib import Path


def write_summary(report: dict, path: Path) -> None:
    tasks: list[str] = report["tasks"]
    entries: list[dict] = report["models"]
    limit = report["limit"]

    baseline_mean = entries[0]["eval"]["mean_score"] * 100.0 if entries else 0.0
    baseline_params = entries[0].get("unique_parameters") if entries else None

    lines = [
        "# Standard Benchmark Evaluation (`lm-evaluation-harness`)",
        "",
        f"- **Suite:** `{report['suite']}`",
        f"- **Tasks:** {', '.join(f'`{t}`' for t in tasks)}",
        f"- **Limit per task:** `{limit if limit is not None else 'FULL (official)'}`",
        f"- **Device / dtype:** `{report['device']}` / `{report['dtype']}`",
        "",
        "| Model | Params | Compression | " + " | ".join(tasks) + " | Mean | Δ Mean |",
        "| :--- | :---: | :---: | " + " | ".join([":---:"] * len(tasks)) + " | :---: | :---: |",
    ]

    for idx, entry in enumerate(entries):
        scores = entry["eval"]["scores"]
        params = entry.get("unique_parameters")
        params_str = f"{params / 1e6:.1f}M" if isinstance(params, int) else "—"
        if isinstance(params, int) and isinstance(baseline_params, int) and baseline_params > 0:
            comp_pct = 100.0 * (baseline_params - params) / baseline_params
            comp_str = "0.0%" if idx == 0 else f"-{comp_pct:.1f}%"
        else:
            comp_str = "—"

        cells = []
        for task in tasks:
            if task in scores:
                val = scores[task]["value"] * 100.0
                err = scores[task]["stderr"]
                cells.append(f"{val:.2f} ± {err * 100.0:.2f}" if err is not None else f"{val:.2f}")
            else:
                cells.append("—")

        mean_pct = entry["eval"]["mean_score"] * 100.0
        delta_str = "—" if idx == 0 else f"{mean_pct - baseline_mean:+.2f} pp"

        lines.append(
            f"| `{entry['label']}` | {params_str} | {comp_str} | "
            + " | ".join(cells)
            + f" | **{mean_pct:.2f}** | {delta_str} |"
        )

    lines.extend([
        "",
        "## Evaluated Checkpoints",
        "",
    ])
    for entry in entries:
        lines.append(
            f"- **`{entry['label']}`:** `{entry['source']}` "
            f"(vocab=`{entry.get('vocab_size', '?')}`, d_ff=`{entry.get('intermediate_size', '?')}`)"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")