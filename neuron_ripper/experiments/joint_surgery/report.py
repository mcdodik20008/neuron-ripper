"""Markdown summary renderer for the physical Joint Surgery experiment."""

from pathlib import Path


def write_summary(report: dict, path: Path) -> None:
    stages = report["stages"]
    base = stages["baseline"]
    pruned_vocab = "vocab_only" in stages
    joint = stages["joint_vocab_mlp" if pruned_vocab else "mlp_only"]

    param_cut = base["unique_parameters"] - joint["unique_parameters"]
    param_cut_pct = 100.0 * param_cut / base["unique_parameters"]
    speedup_b1 = joint["decode_tok_s_b1"] / max(1e-6, base["decode_tok_s_b1"])
    speedup_b8 = joint["decode_tok_s_b8"] / max(1e-6, base["decode_tok_s_b8"])

    lines = [
        "# Dense FFN pruning",
        "",
        f"- **Model:** `{report['model']}`" + (f" (`{report['revision']}`)" if report.get("revision") else ""),
        f"- **Vocabulary:** {'compacted' if pruned_vocab else 'original'}",
        f"- **Device / dtype:** `{report['device']}` / `{report['dtype']}`",
        f"- **FFN pruning budget:** `{report['ffn_count_per_layer']}` channels/layer (`max_envelope_uniform`)",
        f"- **Total compression:** `{base['unique_parameters']:,}` → `{joint['unique_parameters']:,}` "
        f"(**-{param_cut:,} / -{param_cut_pct:.2f}%** parameters)",
        f"- **Weight files on disk:** {base['disk_mb']:.1f} MiB in the input checkpoint, "
        f"{joint['disk_mb']:.1f} MiB in the text model export.",
        f"- **Decode speedup:** `B=1`: **{speedup_b1:.2f}x** | `B=8`: **{speedup_b8:.2f}x**",
        f"- **Saved checkpoint:** `{report['joint_checkpoint_dir']}`",
        f"- **Saved checkpoint SHA256:** `{report['joint_checkpoint_sha256']}`",
        f"- **Reloaded from disk cleanly:** `{report['reload_verified']}`",
        "",
    ]
    if "calibration_corpus" in report:
        corpus = report["calibration_corpus"]
        counts = corpus["token_counts"]
        lines.extend([
            "## Python calibration corpus", "",
            f"The only RMS profile was `{corpus['criterion']}`. It used {corpus['count']} "
            f"prompt and reference-solution pairs from `{corpus['source']}`, "
            f"configuration `{corpus['config']}`, split `{corpus['split']}`, revision `{corpus['revision']}`.", "",
            f"The calibration tokenizer produced {counts['full']:,} positions "
            f"({counts['read']:,} read, {counts['compute']:,} compute). "
            f"The `{corpus['span']}` span contributed {corpus['measured_tokens']:,} positions to RMS.", "",
            "Compute starts at the last token of the prompt and includes the reference solution.", "",
            f"Source SHA-256 `{corpus['source_sha256']}`  ",
            f"Prepared pairs SHA-256 `{corpus['pairs_sha256']}`  ",
            f"Manifest SHA-256 `{corpus['manifest_sha256']}`", "",
        ])
    lines.extend([
        "## 1. Engineering Metrics (Memory, Disk & Throughput)",
        "",
        "| Stage | Vocab | MLP Width | Unique Params | Weight files (MiB) | Weights VRAM (MiB) | Decode B=8 peak VRAM (MiB) | Prefill (tok/s) | Decode B=1 (tok/s) | Decode B=8 (tok/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, s in stages.items():
        lines.append(
            f"| `{name}` | `{s['vocab_size']}` | `{s['intermediate_size']}` | "
            f"`{s['unique_parameters']:,}` | {s['disk_mb']:.1f} | {s['weights_vram_mb']:.1f} | "
            f"{s['peak_vram_mb']:.1f} | {s['prefill_tok_s']:.0f} | "
            f"{s['decode_tok_s_b1']:.1f} | {s['decode_tok_s_b8']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Held-out perplexity",
        "",
        f"Evaluation corpus: {report['ppl_mode']}.",
        "",
        "| Stage | RU PPL | EN PPL |",
        "| :--- | ---: | ---: |",
    ])
    for name, s in stages.items():
        lines.append(f"| `{name}` | {s['ru_ppl']:.2f} | {s['en_ppl']:.2f} |")

    lines.extend([
        "",
        "## 3. Reloaded Joint Checkpoint Sanity Generation",
        "",
        f"**Prompt:** `{report['sanity_generation']['prompt']}`",
        "",
        "```text",
        report["sanity_generation"]["output"],
        "```",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
