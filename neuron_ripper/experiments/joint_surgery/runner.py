"""Prune dense FFNs using MBPP train calibration and evaluate on Wikipedia."""

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import torch
import torch.nn.functional as F
import transformers
from tokenizers import decoders, models
from transformers import AutoTokenizer

from neuron_ripper.datasets.mbpp import DEFAULT_CALIBRATION_DIR, load_mbpp_calibration
from neuron_ripper.experiments import MODEL_HELP, ModelHelpFormatter
from neuron_ripper.methods.language_channels import (
    SpanRmsCriterion,
    down_proj_col_norms,
    select_uniform_masks,
    validate_score_matrix,
)
from neuron_ripper.methods.vocab_pruning import plan_from_checkpoint_dir
from neuron_ripper.models.checkpoints import local_checkpoint_sha256, resolve_checkpoint
from neuron_ripper.models.loader import load_model
from neuron_ripper.models.registry import ModelSourceChoices
from neuron_ripper.models.swiglu.rebuild import architecture_report
from neuron_ripper.models.swiglu.surgery import compact_ffn
from neuron_ripper.models.swiglu.vocab_surgery import compact_vocab, save_pruned_checkpoint
from neuron_ripper.storage import PROJECT_ROOT, default_run_dir

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
PAD_TO_MULTIPLE = 128


@torch.inference_mode()
def benchmark_speed_and_vram(model, tokenizer, prompt: str, *, device: str) -> dict:
    """Measure prefill tok/s, decode tok/s (B=1 and B=8), and peak VRAM."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    def _sync():
        if use_cuda:
            torch.cuda.synchronize()

    # 1. Prefill throughput (B=4, seq_len=512).
    prefill_len = 512
    rep = (prefill_len // max(1, len(prompt_ids))) + 1
    seq = (prompt_ids * rep)[:prefill_len]
    prefill_batch = torch.tensor([seq] * 4, dtype=torch.long, device=device)

    for _ in range(2):
        model(input_ids=prefill_batch, use_cache=False, logits_to_keep=1)
    _sync()
    prefill_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        model(input_ids=prefill_batch, use_cache=False, logits_to_keep=1)
        _sync()
        prefill_times.append(time.perf_counter() - t0)
    prefill_tok_s = (4 * prefill_len) / statistics.median(prefill_times)

    # 2. Decode throughput (fixed 128 new tokens, ignore EOS so timing is exact).
    def _bench_decode(batch_size: int, new_tokens: int = 128) -> tuple[float, float]:
        inp = torch.tensor([prompt_ids] * batch_size, dtype=torch.long, device=device)
        mask = torch.ones_like(inp)
        gen_kwargs = dict(
            input_ids=inp,
            attention_mask=mask,
            min_new_tokens=new_tokens,
            max_new_tokens=new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
        model.generate(**gen_kwargs)
        _sync()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            model.generate(**gen_kwargs)
            _sync()
            times.append(time.perf_counter() - t0)

        peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
        tok_s = (batch_size * new_tokens) / statistics.median(times)
        return tok_s, peak_mb

    decode_b1, _ = _bench_decode(batch_size=1)
    decode_b8, peak_vram_mb = _bench_decode(batch_size=8)

    return {
        "weights_vram_mb": round(_weights_vram_mb(model), 2) if use_cuda else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_tok_s_b1": round(decode_b1, 1),
        "decode_tok_s_b8": round(decode_b8, 1),
    }


@torch.inference_mode()
def run(
    directory: Path,
    *,
    model_id: str = DEFAULT_MODEL,
    ffn_count: int = 512,
    calibration: str = "mbpp-train",
    calibration_dir: Path | None = None,
    calibration_span: str | None = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
    offline: bool = False,
    ppl_tokens: int = 20_000,
    ppl_batch_size: int = 2,
    save_vocab_only: bool = False,
    weights_output: Path | None = None,
    final_output_dir: Path | None = None,
) -> None:
    from .report import write_summary

    criterion, corpus = _prepare_mbpp_profile(calibration, calibration_dir, calibration_span)
    if ppl_tokens < 2 or ppl_batch_size < 1:
        raise ValueError("Wikipedia evaluation needs at least two tokens and a positive batch size")
    snapshot = _resolve_snapshot(model_id, offline=offline)
    src_sha256 = local_checkpoint_sha256(snapshot) if snapshot.is_dir() else None
    ru_texts = _load_raw_ppl_texts("ru", target_tokens=ppl_tokens, offline=offline)
    en_texts = _load_raw_ppl_texts("en", target_tokens=ppl_tokens, offline=offline)

    print(f"Loading baseline {model_id} on {device} ({dtype})...", flush=True)
    model, tokenizer = load_model(snapshot, device=device, dtype=dtype)
    compact_vocabulary = _uses_qwen2_bpe(model, tokenizer)
    if save_vocab_only and not compact_vocabulary:
        raise ValueError("--save-vocab-only requires Qwen2 with a byte-level BPE tokenizer")
    baseline_metrics = _evaluate_stage(
        model,
        tokenizer,
        disk_dir=snapshot,
        ru_texts=ru_texts,
        en_texts=en_texts,
        ppl_tokens=ppl_tokens,
        device=device,
        ppl_batch_size=ppl_batch_size,
    )
    print(
        f"  Baseline: {baseline_metrics['unique_parameters']:,} params | "
        f"{baseline_metrics['disk_mb']:.1f} MB | B1={baseline_metrics['decode_tok_s_b1']} tok/s | "
        f"RU PPL={baseline_metrics['ru_ppl']:.2f}",
        flush=True,
    )

    stages = {"baseline": baseline_metrics}
    plan = None
    if compact_vocabulary:
        print("Applying Qwen2 vocabulary compaction...", flush=True)
        plan = plan_from_checkpoint_dir(snapshot, pad_to_multiple=PAD_TO_MULTIPLE)
        compact_vocab(model, plan)
        with TemporaryDirectory(prefix=".vocab-only-") as vocab_tmp:
            vocab_dir = directory / "vocab_only_checkpoint" if save_vocab_only else Path(vocab_tmp)
            save_pruned_checkpoint(model, snapshot, plan, vocab_dir)
            tokenizer = AutoTokenizer.from_pretrained(vocab_dir, local_files_only=True)
            stages["vocab_only"] = _evaluate_stage(
                model, tokenizer, disk_dir=vocab_dir, ru_texts=ru_texts, en_texts=en_texts,
                ppl_tokens=ppl_tokens, device=device, ppl_batch_size=ppl_batch_size,
            )

    token_counts = criterion.token_counts(tokenizer)
    corpus.update(tokenizer_stage="vocab_only" if compact_vocabulary else "original",
                  token_counts=token_counts, measured_tokens=token_counts[criterion.span])
    print(
        f"Measuring {criterion.name} on {corpus['count']} MBPP pairs "
        f"({corpus['measured_tokens']} positions) "
        f"& applying compact_ffn ({ffn_count}/layer)...",
        flush=True,
    )
    profile = criterion.measure(model, tokenizer)
    norms = down_proj_col_norms(model)
    impact = validate_score_matrix(profile, name=criterion.name, expected_shape=norms.shape) * norms

    remove_masks = select_uniform_masks(impact, ffn_count, largest=False)
    if device.startswith("cuda"):
        # compact_ffn prepares replacement projections before swapping weights.
        model.cpu()
    compacted = compact_ffn(model, remove_masks)
    if compacted is not None:
        model = compacted

    joint_dir = weights_output or (directory / "joint_checkpoint")
    if plan is None:
        model.save_pretrained(joint_dir, safe_serialization=True)
        tokenizer.save_pretrained(joint_dir)
        joint_sha = local_checkpoint_sha256(joint_dir)
    else:
        joint_sha = save_pruned_checkpoint(model, snapshot, plan, joint_dir)

    # Free BOTH references before reloading so Peak VRAM reflects a single model.
    del model, compacted
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Reloading saved Joint checkpoint from {joint_dir} for final verification...", flush=True)
    reloaded_model, reloaded_tokenizer = load_model(joint_dir, device=device, dtype=dtype)
    joint_metrics = _evaluate_stage(
        reloaded_model,
        reloaded_tokenizer,
        disk_dir=joint_dir,
        ru_texts=ru_texts,
        en_texts=en_texts,
        ppl_tokens=ppl_tokens,
        device=device,
        ppl_batch_size=ppl_batch_size,
    )
    reload_verified = (
        joint_metrics["vocab_size"] == (plan.padded_vocab_size if plan else baseline_metrics["vocab_size"])
        and joint_metrics["intermediate_size"] == baseline_metrics["intermediate_size"] - ffn_count
        and joint_metrics["tied_embeddings"] == baseline_metrics["tied_embeddings"]
    )

    sanity_prompt = ru_texts[0][:128]
    enc = reloaded_tokenizer(
        sanity_prompt, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False,
    ).to(device)
    out = reloaded_model.generate(
        **enc,
        max_new_tokens=48,
        do_sample=False,
        pad_token_id=reloaded_tokenizer.eos_token_id,
    )
    sanity_output = reloaded_tokenizer.decode(out[0], skip_special_tokens=True)

    print(
        f"  Joint ({calibration}): {joint_metrics['unique_parameters']:,} params | "
        f"{joint_metrics['disk_mb']:.1f} MB | B1={joint_metrics['decode_tok_s_b1']} tok/s | "
        f"RU PPL={joint_metrics['ru_ppl']:.2f}",
        flush=True,
    )

    reported_joint_dir = weights_output or ((final_output_dir or directory) / "joint_checkpoint")
    stages["joint_vocab_mlp" if compact_vocabulary else "mlp_only"] = joint_metrics
    report = {
        "model": str(model_id),
        "revision": snapshot.name if snapshot.parent.name == "snapshots" else None,
        "local_checkpoint_sha256": src_sha256,
        "joint_checkpoint_dir": str(reported_joint_dir),
        "joint_checkpoint_sha256": joint_sha,
        "reload_verified": reload_verified,
        "ffn_count_per_layer": ffn_count,
        "calibration": calibration,
        "calibration_corpus": corpus,
        "device": device,
        "dtype": dtype,
        "ppl_mode": "wikimedia/wikipedia (20231101.ru and 20231101.en, train split, starting at row 500)",
        "stages": stages,
        "sanity_generation": {
            "prompt": sanity_prompt,
            "output": sanity_output,
        },
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    if save_vocab_only:
        report["vocab_only_checkpoint_dir"] = str((final_output_dir or directory) / "vocab_only_checkpoint")
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    write_summary(report, directory / "summary.md")
    print("Done! Summary written to", directory / "summary.md", flush=True)


def _resolve_snapshot(model_id: str, *, offline: bool) -> Path:
    return Path(resolve_checkpoint(model_id, allow_download=not offline))


def _uses_qwen2_bpe(model, tokenizer) -> bool:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return (model.config.model_type == "qwen2" and backend is not None
            and isinstance(backend.model, models.BPE) and isinstance(backend.decoder, decoders.ByteLevel))


def _checkpoint_disk_mb(directory: Path) -> float:
    files = list(directory.glob("*.safetensors"))
    if not files:
        files = list(directory.glob("*.bin"))
    return sum(f.stat().st_size for f in files) / (1024 * 1024)


def _weights_vram_mb(model) -> float:
    seen = set()
    total_bytes = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total_bytes += p.numel() * p.element_size()
    return total_bytes / (1024 * 1024)


def _load_raw_ppl_texts(lang: str, *, target_tokens: int, offline: bool) -> list[str]:
    cache_path = PROJECT_ROOT / "data" / "wiki_eval.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))[lang]
    if offline:
        raise FileNotFoundError(f"Offline evaluation requires the Wikipedia data at {cache_path}")
    from datasets import load_dataset

    cfg = "20231101.ru" if lang == "ru" else "20231101.en"
    stream = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
    texts: list[str] = []
    approx_tokens = 0
    for idx, row in enumerate(stream):
        if idx < 500:
            continue
        text = (row.get("text") or "").strip()
        if len(text) < 200:
            continue
        texts.append(text)
        approx_tokens += len(text) // 3
        if approx_tokens >= target_tokens * 2:
            break
    return texts


def _tokenize_chunks(
    tokenizer,
    texts: list[str],
    *,
    target_tokens: int,
    chunk_size: int = 512,
) -> list[list[int]]:
    all_ids: list[int] = []
    eos = tokenizer.eos_token_id
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            all_ids.extend(ids)
            if eos is not None:
                all_ids.append(eos)
        if len(all_ids) >= target_tokens:
            all_ids = all_ids[:target_tokens]
            break
    if len(all_ids) < 2:
        raise ValueError("Wikipedia evaluation needs at least two tokens")
    if len(all_ids) < chunk_size:
        return [all_ids]
    return [
        all_ids[i : i + chunk_size]
        for i in range(0, len(all_ids) - chunk_size + 1, chunk_size)
    ]


@torch.inference_mode()
def evaluate_ppl(model, chunks: list[list[int]], *, batch_size: int) -> float:
    device = model.get_input_embeddings().weight.device
    total_loss = 0.0
    total_tokens = 0
    for i in range(0, len(chunks), batch_size):
        batch = torch.tensor(chunks[i : i + batch_size], dtype=torch.long, device=device)
        targets = batch[:, 1:]
        logits = model(input_ids=batch[:, :-1], use_cache=False).logits
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += targets.numel()
    return math.exp(total_loss / total_tokens)


def _evaluate_stage(
    model,
    tokenizer,
    *,
    disk_dir: Path,
    ru_texts: list[str],
    en_texts: list[str],
    ppl_tokens: int,
    device: str,
    ppl_batch_size: int = 2,
) -> dict:
    arch = architecture_report(model)
    speed = benchmark_speed_and_vram(model, tokenizer, ru_texts[0][:128], device=device)
    ru_chunks = _tokenize_chunks(tokenizer, ru_texts, target_tokens=ppl_tokens)
    en_chunks = _tokenize_chunks(tokenizer, en_texts, target_tokens=ppl_tokens)
    return {
        "vocab_size": arch["vocab_size"],
        "intermediate_size": model.config.intermediate_size,
        "unique_parameters": arch["unique_parameters"],
        "tied_embeddings": arch["tied_embeddings"],
        "disk_mb": round(_checkpoint_disk_mb(disk_dir), 2),
        **speed,
        "ru_ppl_tokens": sum(len(chunk) - 1 for chunk in ru_chunks),
        "en_ppl_tokens": sum(len(chunk) - 1 for chunk in en_chunks),
        "ru_ppl": round(evaluate_ppl(model, ru_chunks, batch_size=ppl_batch_size), 4),
        "en_ppl": round(evaluate_ppl(model, en_chunks, batch_size=ppl_batch_size), 4),
    }


def _prepare_mbpp_profile(calibration: str, directory: Path | None, span: str | None):
    if calibration != "mbpp-train":
        raise ValueError("Use --calibration mbpp-train for joint surgery")
    span = "compute" if span is None else span
    pairs, metadata = load_mbpp_calibration(directory if directory is not None else DEFAULT_CALIBRATION_DIR)
    criterion = SpanRmsCriterion(name=f"python_{span}", pairs=pairs, span=span)
    metadata.update(span=span, criterion=criterion.name)
    return criterion, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=MODEL_HELP, formatter_class=ModelHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=ModelSourceChoices(), metavar="MODEL_ID_OR_DIR",
                        help="Hub ID or local checkpoint directory for a supported architecture. See model IDs below.")
    parser.add_argument("--count", type=int, default=512, metavar="N",
                        help="Number of channels to remove from each MLP; at least zero and below its width.")
    parser.add_argument(
        "--calibration",
        default="mbpp-train",
        choices=("mbpp-train",),
        help="Corpus used to measure FFN activations.",
    )
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR, metavar="DIR",
                        help="Directory containing the prepared MBPP pairs.jsonl and manifest.json.")
    parser.add_argument("--calibration-span", default="compute", choices=("full", "read", "compute"),
                        help="Token positions used for MBPP RMS.")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"), help="Compute device.")
    parser.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16"), help="Compute precision.")
    parser.add_argument("--offline", action="store_true", default=False, help="Use only locally available weights and Wikipedia texts.")
    parser.add_argument("--ppl-tokens", type=int, default=20_000, metavar="N",
                        help="Target number of Wikipedia tokens per language, at least 2.")
    parser.add_argument("--ppl-batch-size", type=int, default=2, metavar="N",
                        help="Number of sequences per perplexity batch, at least 1.")
    parser.add_argument("--save-vocab-only", action="store_true", default=False,
                        help="Keep the intermediate byte-level Qwen2 model in OUTPUT/vocab_only_checkpoint.")
    parser.add_argument("--weights-output", type=Path, default=None, metavar="DIR",
                        help="Separate destination for pruned weights. Omit to use OUTPUT/joint_checkpoint.")
    parser.add_argument("--output", type=Path, default=None, metavar="NEW_DIR",
                        help="New directory for the run report. Omit to create a timestamped directory under runs/.")
    args = parser.parse_args()

    suffix = f"joint-surgery-{args.count}-{args.calibration}-{args.calibration_span}"
    output = (args.output or default_run_dir(args.model, suffix)).resolve()
    if output.exists():
        parser.error(f"Choose a new output directory. Already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".joint-surgery-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        run(
            stage,
            model_id=args.model,
            ffn_count=args.count,
            calibration=args.calibration,
            calibration_dir=args.calibration_dir,
            calibration_span=args.calibration_span,
            device=args.device,
            dtype=args.dtype,
            offline=args.offline,
            ppl_tokens=args.ppl_tokens,
            ppl_batch_size=args.ppl_batch_size,
            save_vocab_only=args.save_vocab_only,
            weights_output=args.weights_output.resolve() if args.weights_output else None,
            final_output_dir=output,
        )
        stage.rename(output)
    print(output, flush=True)


r"""
# Для --offline заранее скачайте веса. Для следующего прогона замените run-01 на run-02 в обоих путях.
# PowerShell
python -m neuron_ripper.experiments.joint_surgery.runner `
    --model Qwen/Qwen2.5-7B `
    --count 1920 `
    --calibration mbpp-train `
    --calibration-dir data/calibration/mbpp-train `
    --calibration-span compute `
    --device cuda `
    --dtype bfloat16 `
    --offline `
    --ppl-tokens 20000 `
    --ppl-batch-size 2 `
    --save-vocab-only `
    --weights-output runs/Qwen/Qwen2.5-7B/mbpp-1920/run-01/joint_checkpoint `
    --output runs/Qwen/Qwen2.5-7B/mbpp-1920/run-01/report

# Bash
python -m neuron_ripper.experiments.joint_surgery.runner \
    --model Qwen/Qwen2.5-7B \
    --count 1920 \
    --calibration mbpp-train \
    --calibration-dir data/calibration/mbpp-train \
    --calibration-span compute \
    --device cuda \
    --dtype bfloat16 \
    --offline \
    --ppl-tokens 20000 \
    --ppl-batch-size 2 \
    --save-vocab-only \
    --weights-output runs/Qwen/Qwen2.5-7B/mbpp-1920/run-01/joint_checkpoint \
    --output runs/Qwen/Qwen2.5-7B/mbpp-1920/run-01/report
"""
if __name__ == "__main__":
    main()
