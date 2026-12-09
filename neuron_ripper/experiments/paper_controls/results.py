"""Recompute the control tables and their paired task-level bootstrap intervals."""

import csv
import hashlib
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np


REFERENCE = Path(__file__).resolve().parents[3] / "references/qwen2.5-7b"
HE, MB, CRUX, EN, RU = ("humaneval_plus", "mbpp_plus", "cruxeval_o", "humaneval_xl_en", "humaneval_xl_ru")
SUITES = (HE, MB, CRUX, EN, RU)
GROUPS = {"program_generation_542": (HE, MB), "common_1342": (HE, MB, CRUX), "all_1502": SUITES,
          **{suite: (suite,) for suite in SUITES}, "xl_bilingual_160": (EN, RU)}
CHANNELS = ("compute", "full", "random0", "random1", "random2")
ARCHIVE_LABELS = (*("channel_" + v for v in CHANNELS), "matched_compute", "matched_base")


def _paired_effect(differences):
    total = sum(len(d) for d in differences.values())
    delta = sum(int(d.sum()) for d in differences.values())
    if EN in differences and RU in differences:
        # Both language prompts translate the same underlying problem.
        differences["translations"] = differences.pop(EN) + differences.pop(RU)
    draws = np.zeros(100_000, dtype=np.int32)
    rng = np.random.default_rng(20261205)
    for stratum in differences.values():
        values, counts = np.unique(stratum, return_counts=True)
        sampled = rng.multinomial(len(stratum), counts / len(stratum), size=len(draws))
        draws += (sampled @ values).astype(np.int32)
    ci = np.quantile(100 * draws / total, (.025, .975), method="linear")
    return dict(total=total, delta_tasks=delta, delta_pp=round(100 * delta / total, 6),
                paired_ci95_pp=ci.round(6).tolist())


def _paired(left, right, suites):
    differences = {s: left[s] - right[s] for s in suites}
    pairs = np.concatenate(list(differences.values()))
    a_only, b_only = (int(np.sum(pairs == value)) for value in (1, -1))
    both = sum(int(np.sum(left[s] * right[s])) for s in suites)
    return dict(both_passed=both, a_only=a_only, b_only=b_only, both_failed=len(pairs) - both - a_only - b_only,
                **_paired_effect(differences))


def summarize(verdicts, *, comparisons=None, interaction=None):
    """Consume {model: {suite: {ordered task ID: passed}}}. Pair signs follow model order."""
    first = next(iter(verdicts.values()))
    if list(first[EN]) != list(first[RU]):
        raise ValueError("The English and Russian XL task IDs must be paired")
    arrays = {}
    for label, model in verdicts.items():
        arrays[label] = {}
        for suite in SUITES:
            rows = model[suite]
            if not rows or list(rows) != list(first[suite]) or any(type(v) is not bool for v in rows.values()):
                raise ValueError(f"{label}/{suite}: expected matching ordered IDs and boolean verdicts")
            arrays[label][suite] = np.fromiter(rows.values(), dtype=np.int8)
    comparisons = tuple(combinations(arrays, 2)) if comparisons is None else tuple(comparisons)
    result = {}
    for group, suites in GROUPS.items():
        counts = {}
        for label, model in arrays.items():
            total = sum(len(model[s]) for s in suites)
            passed = sum(int(model[s].sum()) for s in suites)
            counts[label] = dict(passed=passed, total=total, pass_at_1_pct=round(100 * passed / total, 6))
        pairs = {f"{a}_minus_{b}": _paired(arrays[a], arrays[b], suites) for a, b in comparisons}
        result[group] = dict(models=counts, paired=pairs)
        if interaction is not None:
            a, b, c, d = (arrays[label] for label in interaction)
            result[group]["interaction"] = _paired_effect({s: (a[s] - b[s]) - (c[s] - d[s]) for s in suites})
    return result


def read_verdicts(path, labels, *, suites=SUITES):
    """Load binary verdicts and validate all suite IDs against the archived generation order."""
    verdicts = {label: {s: {} for s in suites} for label in labels}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["benchmark", "task_id", *labels]:
            raise ValueError(f"{path}: unexpected verdict columns")
        for row in reader:
            suite, task = row["benchmark"], row["task_id"]
            if suite not in suites or not task or task in verdicts[labels[0]][suite]:
                raise ValueError(f"Unknown suite or duplicate task: {suite}/{task}")
            for label in labels:
                if row[label] not in ("0", "1"):
                    raise ValueError(f"{suite}/{task}/{label}: expected 0 or 1")
                verdicts[label][suite][task] = row[label] == "1"
    benchmarks = json.loads((REFERENCE / "code-benchmarks-int4/report.json").read_bytes())["benchmarks"]
    for suite, rows in verdicts[labels[0]].items():
        ids = json.dumps(list(rows), ensure_ascii=False, separators=(",", ":")).encode()
        if hashlib.sha256(ids).hexdigest() != benchmarks[suite]["ordered_task_ids_sha256"]:
            raise ValueError(f"{suite}: task IDs differ from the original generation order")
    return verdicts


def weight_norm_comparison(norm_verdicts):
    """Compare the new norm-only variant to the five masks scored on the same GPTQ inputs."""
    archived = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    models = {rule: archived["channel_" + rule] for rule in CHANNELS}
    models["norm"] = norm_verdicts
    return summarize(models, comparisons=[(rule, "norm") for rule in CHANNELS])


def wifv_comparison(wifv_verdicts):
    """Compare with the historical compute checkpoint that used the same continuous GPTQ windows."""
    earlier = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    return summarize({"wifv": wifv_verdicts, "compute": earlier["channel_compute"]})


def pruning_budget_comparison(compute3840, norm3840):
    """Compare two rule-matched widths, including the task-paired difference in their advantages."""
    earlier = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    norm = read_verdicts(REFERENCE / "weight-norm/verdicts.csv", ("channel_norm",))
    models = dict(compute3840=compute3840, norm3840=norm3840,
                  compute1920=earlier["channel_compute"], norm1920=norm["channel_norm"])
    return summarize(models, comparisons=[("compute3840", "norm3840"), ("compute3840", "compute1920"),
                                          ("norm3840", "norm1920")],
                     interaction=("compute3840", "norm3840", "compute1920", "norm1920"))


def _overlap(first, second):
    return sum(np.intersect1d(a, b, assume_unique=True).size for a, b in zip(first, second, strict=True))


def norm_mask_overlaps():
    from .channels import published_mask

    norm = published_mask("norm")
    return {rule: _overlap(norm, published_mask(rule)) for rule in CHANNELS}


def budget_mask_overlaps():
    from .channels import published_mask

    compute, norm = (published_mask(rule, count=3840) for rule in ("compute", "norm"))
    return {"compute_and_norm_out_of_107520": _overlap(compute, norm),
            "compute1920_in_compute3840_out_of_53760": _overlap(published_mask("compute"), compute),
            "norm1920_in_norm3840_out_of_53760": _overlap(published_mask("norm"), norm)}


def _impact_shares(layer_totals, removed_by_layer):
    total, removed = np.asarray(layer_totals), np.asarray(removed_by_layer)
    if total.shape != (28,) or removed.shape != total.shape or not np.all((0 <= removed) & (removed <= total)):
        raise ValueError("Invalid per-layer squared scores")
    return {"all_layers_pct": round(100 * float(removed.sum() / total.sum()), 6),
            "last_layer_contribution_pp": round(100 * float(removed[-1] / total.sum()), 6),
            "without_last_layer_pct": round(100 * float(removed[:-1].sum() / total[:-1].sum()), 6)}


def calibration_impact(profile):
    """Partition squared solution-token calibration scores by layer and published physical mask."""
    from .channels import BUDGET, LAYERS, WIDTH, mask_digest, published_mask

    profile = Path(profile)
    fingerprint = hashlib.sha256(profile.read_bytes()).hexdigest()
    expected = json.loads((BUDGET / "mask.json").read_bytes())["variants"]["compute"]["source_score_sha256"]
    if fingerprint != expected:
        raise ValueError("Calibration impact: different source profile")
    scores = np.load(profile, allow_pickle=False)
    if scores.shape != (LAYERS, WIDTH) or scores.dtype != np.float32 or not np.all(np.isfinite(scores) & (scores >= 0)):
        raise ValueError("Expected finite nonnegative FP32 scores in original layer/channel order")
    ranked = np.sort(np.argsort(scores, axis=1, kind="stable")[:, :3840], axis=1)
    if not np.array_equal(ranked, published_mask("compute", count=3840)):
        raise ValueError("Score ranking differs from the physical compute3840 mask")
    squared = np.square(scores, dtype=np.float64)
    totals = squared.sum(axis=1).tolist()
    masks = {}
    for count, rules in [(1920, (*CHANNELS, "norm")), (3840, ("compute", "norm"))]:
        for rule in rules:
            ids = published_mask(rule, count)
            removed = np.take_along_axis(squared, ids, axis=1).sum(axis=1).tolist()
            masks[f"{rule}_{count}"] = {"mask_sha256": mask_digest(rule, count), "removed_per_layer": count,
                                        "removed_sumsq_by_layer": removed, **_impact_shares(totals, removed)}
    return {"profile_sha256": fingerprint, "layer_total_sumsq": totals, "masks": masks}


def verify_calibration_impact(profile=None):
    from .channels import mask_digest

    report = json.loads((REFERENCE / "pruning-budget/calibration-impact.json").read_bytes())["statistics"]
    expected = {f"{rule}_1920" for rule in (*CHANNELS, "norm")} | {"compute_3840", "norm_3840"}
    if set(report["masks"]) != expected:
        raise ValueError("Calibration impact: unexpected set of published masks")
    for name, mask in report["masks"].items():
        rule, count = name.rsplit("_", 1)
        if mask["removed_per_layer"] != int(count) or mask["mask_sha256"] != mask_digest(rule, int(count)):
            raise ValueError(f"{name}: published mask identity differs")
        shares = _impact_shares(report["layer_total_sumsq"], mask["removed_sumsq_by_layer"])
        if any(mask[key] != value for key, value in shares.items()):
            raise ValueError(f"{name}: published calibration shares differ")
    if profile is not None and report != calibration_impact(profile):
        raise ValueError("Calibration impact: per-layer sums differ from the original profile")
    print("Calibration impact verified from " + ("the FP32 profile and eight masks" if profile else "the per-layer sums"))


def verify_weight_norm():
    directory = REFERENCE / "weight-norm"
    report = json.loads((directory / "report.json").read_bytes())
    protocol = (directory / "protocol.json").read_bytes()
    if hashlib.sha256(protocol).hexdigest() != report["protocol_sha256"]:
        raise ValueError("Weight norm: published comparison protocol changed")
    if norm_mask_overlaps() != report["common_removed_channels_out_of_53760"]:
        raise ValueError("Weight norm: published mask intersections differ")
    verdicts = read_verdicts(directory / "verdicts.csv", ("channel_norm",))
    if weight_norm_comparison(verdicts["channel_norm"]) != report["results"]:
        raise ValueError("Weight norm: published counts or paired intervals differ")
    print("Weight norm verified: 1502 prompts, five mask intersections and all paired intervals")


def verify_pruning_budget():
    directory = REFERENCE / "pruning-budget"
    report = json.loads((directory / "report.json").read_bytes())
    if hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest() != report["protocol_sha256"]:
        raise ValueError("Pruning budget: published comparison protocol changed")
    if budget_mask_overlaps() != report["mask_overlap_counts"]:
        raise ValueError("Pruning budget: published mask intersections differ")
    verdicts = read_verdicts(directory / "verdicts.csv", ("budget_compute", "budget_norm"))
    if pruning_budget_comparison(verdicts["budget_compute"], verdicts["budget_norm"]) != report["results"]:
        raise ValueError("Pruning budget: published counts, paired intervals or interaction differ")
    print("Pruning budget verified: 3004 verdicts, within-rule mask intersections and paired interaction")


def _wifv_overlap():
    from .channels import published_mask

    compute, wifv = (published_mask(rule) for rule in ("compute", "wifv"))
    return {"common_removed_channels": int(_overlap(compute, wifv)), "removed_per_mask": int(compute.size)}


def _mixed_overlaps():
    from .channels import published_mask

    mixed = published_mask("mixed")
    rules = ("compute", "full", "wifv", "norm", "random0", "random1", "random2")
    return {
        "removed_per_mask": int(mixed.size),
        "common_removed_channels": {rule: int(_overlap(mixed, published_mask(rule))) for rule in rules},
    }


def mixed_comparison(mixed_verdicts):
    """Compare mixed-domain calibration against compute, full, wifv, and norm."""
    earlier = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    wifv = read_verdicts(REFERENCE / "wifv/verdicts.csv", ("channel_wifv",))["channel_wifv"]
    norm = read_verdicts(REFERENCE / "weight-norm/verdicts.csv", ("channel_norm",))["channel_norm"]
    models = {
        "mixed": mixed_verdicts,
        "compute": earlier["channel_compute"],
        "full": earlier["channel_full"],
        "wifv": wifv,
        "norm": norm,
    }
    return summarize(models, comparisons=[("mixed", other) for other in ("compute", "full", "wifv", "norm")])


def _publish_single_control(work, *, out_dir, label, comparison_key, overlap_key, overlap_fn, verify_fn):
    """Rebuild a single-variant public report and per-task verdicts from a finished local run."""
    from . import benchmark as bench
    from neuron_ripper.experiments.code_benchmarks.cruxeval import jsonl_rows, write_atomic

    code = Path(work) / "code"
    scored = bench.read(code / f"comparison-{label}.json")
    runtime = bench.read(code / f"{label}.runtime.json")
    checkpoint = Path(work) / "int4" / label
    receipt = bench.quantization_receipt(checkpoint, label)
    plan = bench.read(out_dir / "protocol.json")
    expected_bytes = plan.get("known_before_wifv", plan.get("known_before_mixed", {}))
    weight_bytes = expected_bytes.get("compute_weight_bytes", expected_bytes.get("weight_bytes"))
    expected_cal = (
        plan.get("calibration_samples", 128),
        plan.get("calibration_tokens", 128 * 2048),
    )
    if (runtime["quantization"] != receipt or runtime["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or (weight_bytes is not None and receipt["weight_bytes"] != weight_bytes)
            or receipt["calibration_jsonl_sha256"] != plan["calibration_input_jsonl_sha256"]
            or (receipt["calibration_samples"], receipt["calibration_tokens"]) != expected_cal
            or bench.digest(checkpoint / "tokenizer.json") != plan["model"]["tokenizer_sha256"]):
        raise ValueError(f"{label}: checkpoint, tokenizer or calibration differs from the protocol")

    protocols = bench.verified_prompts(code)
    bench.verify_workers()
    checked = bench.collect_results(code, {label: runtime}, protocols)
    if any(scored[key] != value for key, value in checked.items()):
        raise ValueError(f"{label}: local scores, response hashes or generation logs differ from the scoring report")

    specs = bench.read(REFERENCE / "code-benchmarks/report.json")["benchmarks"]
    if (scored["evalplus_image_id"] != specs[HE]["protocol"]["docker_image_id"]
            or scored["python_image"] != specs[CRUX]["protocol"]["docker_image"]):
        raise ValueError(f"{label}: scoring images differ from the archived evaluators")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("benchmark", "task_id", label))
    for suite in SUITES:
        scores = code / "scores" / suite / f"{label}.jsonl"
        marker = code / "generations" / suite / f"{label}.done"
        meta = scores.with_suffix(".metadata.json")
        series = checked["series"][label][suite]
        spec = specs[suite]["protocol"]
        expected = dict(protocols[suite], checkpoint_sha256=receipt["checkpoint_sha256"])
        if suite in (HE, MB):
            evaluator = {"image_id": scored["evalplus_image_id"], "evalplus_commit": spec["evaluator_commit"]}
        else:
            evaluator = {"image": scored["python_image"], "worker_sha256": spec["worker_sha256"],
                         "checkpoint_sha256": receipt["checkpoint_sha256"], "dataset_sha256": series["dataset_sha256"]}
        metadata, done = bench.read(meta), bench.read(marker)
        if (any(metadata[key] != value for key, value in evaluator.items())
                or any(done[key] != value for key, value in expected.items())
                or done["generation_sha256"] != series["generation_sha256"]):
            raise ValueError(f"{label}/{suite}: evaluator, generation settings or checkpoint changed")
        expected.pop("rows")
        if bench.read(marker.with_suffix(".protocol.json")) != expected:
            raise ValueError(f"{label}/{suite}: incompatible decoding protocol")
        rows = jsonl_rows(scores.read_bytes())
        writer.writerows((suite, row["task_id"], int(row["passed"])) for row in rows)
        series.update(worker_sha256=spec["worker_sha256"], scoring_metadata_sha256=bench.digest(meta),
                      generation_marker_sha256=bench.digest(marker),
                      ordered_verdicts_sha256=hashlib.sha256(bytes(row["passed"] for row in rows)).hexdigest())

    report = {"protocol_sha256": bench.digest(out_dir / "protocol.json"), "runtime": checked["runtime"],
              "generation": checked["generation"], "series": checked["series"],
              "evalplus_image_id": scored["evalplus_image_id"], "python_image": scored["python_image"],
              "results": checked[comparison_key]}
    if overlap_key is not None and overlap_fn is not None:
        report[overlap_key] = overlap_fn()
    write_atomic(out_dir / "verdicts.csv", stream.getvalue().encode("utf-8"))
    bench.write(out_dir / "report.json", report)
    verify_fn()


def publish_wifv(work):
    """Rebuild the public WIFV report and per-task verdicts from a finished local run."""
    _publish_single_control(
        work,
        out_dir=REFERENCE / "wifv",
        label="channel_wifv",
        comparison_key="wifv_comparison",
        overlap_key="mask_overlap_with_historical_compute",
        overlap_fn=_wifv_overlap,
        verify_fn=verify_wifv,
    )


def publish_mixed(work):
    """Rebuild the public mixed-domain calibration report and verdicts from a finished local run."""
    _publish_single_control(
        work,
        out_dir=REFERENCE / "mixed-cal",
        label="channel_mixed",
        comparison_key="mixed_comparison",
        overlap_key="mask_overlaps",
        overlap_fn=_mixed_overlaps,
        verify_fn=verify_mixed,
    )


def vocab_comparison(vocab_verdicts):
    """Compare vocab-only pruning against matched_base and matched_compute."""
    earlier = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    models = {
        "vocab": vocab_verdicts,
        "base": earlier["matched_base"],
        "compute": earlier["matched_compute"],
    }
    return summarize(models, comparisons=[("vocab", "base"), ("compute", "vocab"), ("compute", "base")])


def publish_vocab(work):
    """Rebuild the public vocab-only report and verdicts from a finished local run."""
    _publish_single_control(
        work,
        out_dir=REFERENCE / "vocab-only",
        label="matched_vocab",
        comparison_key="vocab_comparison",
        overlap_key=None,
        overlap_fn=None,
        verify_fn=verify_vocab,
    )


def verify_wifv():
    directory = REFERENCE / "wifv"
    protocol_sha256 = hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest()
    mask = json.loads((directory / "mask.json").read_bytes())
    overlap = _wifv_overlap()
    if (mask["protocol_sha256"] != protocol_sha256
            or mask["overlap"]["with_historical_compute"] != overlap["common_removed_channels"]
            or mask["overlap"]["total_removed"] != overlap["removed_per_mask"]):
        raise ValueError("WIFV: mask differs from the published protocol or intersection")
    report_path, verdict_path = directory / "report.json", directory / "verdicts.csv"
    if report_path.exists() != verdict_path.exists():
        raise ValueError("WIFV: results require both report.json and verdicts.csv")
    if not report_path.exists():
        print("WIFV protocol and mask verified; no task scores published")
        return
    report = json.loads(report_path.read_bytes())
    if protocol_sha256 != report["protocol_sha256"]:
        raise ValueError("WIFV: published comparison protocol changed")
    if overlap != report["mask_overlap_with_historical_compute"]:
        raise ValueError("WIFV: published mask intersection differs")
    label = "channel_wifv"
    verdicts = read_verdicts(verdict_path, (label,))[label]
    for suite, rows in verdicts.items():
        if hashlib.sha256(bytes(rows.values())).hexdigest() != report["series"][label][suite]["ordered_verdicts_sha256"]:
            raise ValueError(f"WIFV/{suite}: released verdicts differ from the scoring output")
    if wifv_comparison(verdicts) != report["results"]:
        raise ValueError("WIFV: published counts, discordant pairs or intervals differ")
    print("WIFV verified: 1502 paired verdicts, mask overlap and all stratified intervals")


def verify_mixed():
    directory = REFERENCE / "mixed-cal"
    protocol_sha256 = hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest()
    mask = json.loads((directory / "mask.json").read_bytes())
    overlaps = _mixed_overlaps()
    if (mask["protocol_sha256"] != protocol_sha256
            or mask["overlap"]["total_removed"] != overlaps["removed_per_mask"]
            or mask["overlap"]["common_removed_channels"] != overlaps["common_removed_channels"]):
        raise ValueError("Mixed-cal: mask differs from the published protocol or intersections")
    report_path, verdict_path = directory / "report.json", directory / "verdicts.csv"
    if report_path.exists() != verdict_path.exists():
        raise ValueError("Mixed-cal: results require both report.json and verdicts.csv")
    if not report_path.exists():
        print("Mixed-domain calibration protocol and mask verified; no task scores published")
        return
    report = json.loads(report_path.read_bytes())
    if protocol_sha256 != report["protocol_sha256"]:
        raise ValueError("Mixed-cal: published comparison protocol changed")
    if overlaps != report["mask_overlaps"]:
        raise ValueError("Mixed-cal: published mask intersections differ")
    label = "channel_mixed"
    verdicts = read_verdicts(verdict_path, (label,))[label]
    for suite, rows in verdicts.items():
        if hashlib.sha256(bytes(rows.values())).hexdigest() != report["series"][label][suite]["ordered_verdicts_sha256"]:
            raise ValueError(f"Mixed-cal/{suite}: released verdicts differ from the scoring output")
    if mixed_comparison(verdicts) != report["results"]:
        raise ValueError("Mixed-cal: published counts, discordant pairs or intervals differ")
    print("Mixed-cal verified: 1502 paired verdicts, mask overlaps and all stratified intervals")


def verify_vocab():
    directory = REFERENCE / "vocab-only"
    protocol_sha256 = hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest()
    report_path, verdict_path = directory / "report.json", directory / "verdicts.csv"
    if report_path.exists() != verdict_path.exists():
        raise ValueError("Vocab-only: results require both report.json and verdicts.csv")
    if not report_path.exists():
        print("Vocab-only protocol verified; no task scores published")
        return
    report = json.loads(report_path.read_bytes())
    if protocol_sha256 != report["protocol_sha256"]:
        raise ValueError("Vocab-only: published comparison protocol changed")
    label = "matched_vocab"
    verdicts = read_verdicts(verdict_path, (label,))[label]
    for suite, rows in verdicts.items():
        if hashlib.sha256(bytes(rows.values())).hexdigest() != report["series"][label][suite]["ordered_verdicts_sha256"]:
            raise ValueError(f"Vocab-only/{suite}: released verdicts differ from the scoring output")
    if vocab_comparison(verdicts) != report["results"]:
        raise ValueError("Vocab-only: published counts, discordant pairs or intervals differ")
    print("Vocab-only verified: 1502 paired verdicts and all stratified intervals")


def verify_published():
    """Audit the released per-task metrics against the archived IDs and paired reports."""
    verdicts = read_verdicts(REFERENCE / "control-verdicts.csv", ARCHIVE_LABELS)
    verify_reference_tables(verdicts["channel_compute"])
    channel = summarize({label: verdicts["channel_" + label] for label in CHANNELS})
    matched = summarize({label: verdicts["matched_" + label] for label in ("compute", "base")})
    reference_channel = json.loads((REFERENCE / "channel-selection/report.json").read_bytes())["results"]
    reference_matched = json.loads((REFERENCE / "matched-gptq/report.json").read_bytes())["results"]
    for name in GROUPS:
        for key in ("models", "paired"):
            if channel[name][key] != reference_channel[name][key]:
                raise ValueError(f"Channel selection: published {name}/{key} differs")
        pair = dict(matched[name]["paired"]["compute_minus_base"])
        for old, new in (("a_only", "left_only"), ("b_only", "right_only"), ("paired_ci95_pp", "ci95_pp")):
            pair[new] = pair.pop(old)
        archived = reference_matched[name]
        if matched[name]["models"] != archived["matched"] or pair != archived["compute_minus_base"]:
            raise ValueError(f"Matched GPTQ: published {name} differs")
    print("Initial five Table 4 masks verified: 1502 prompts each, all paired intervals")
    print("Table 5 verified: two GPTQ checkpoints, 1502 prompts each, all paired intervals")
    verify_base_overlap(verdicts["matched_base"])
    verify_weight_norm()
    verify_pruning_budget()
    verify_calibration_impact()
    verify_wifv()
    verify_mixed()
    verify_vocab()


def verify_reference_tables(compact):
    """Recompute Tables 1–3 from task verdicts and the archived generation traces."""
    directory = REFERENCE / "code-benchmarks-int4"
    report = json.loads((directory / "report.json").read_bytes())
    base, pruned = "qwen25_7b_base", "qwen25_7b_mbpp1920"
    hub, int4 = base + "_gptq4", pruned + "_gptq4"
    rows = read_verdicts(directory / "bf16-verdicts.csv", (base, pruned))
    rows[hub] = read_verdicts(directory / "base-verdicts.csv", ("hub_base",))["hub_base"]
    rows[int4] = compact
    pooled = report["pooled_by_prompt"]
    for model, verdicts in rows.items():
        counts = tuple(sum(verdicts[suite].values()) for suite in SUITES)
        measured = [report["benchmarks"][suite]["models"][model] for suite in SUITES]
        total = pooled["total_per_model"]
        if (counts != tuple(r["passed"] for r in measured)
                or sum(counts) != pooled["models"][model]["passed"]
                or round(100 * sum(counts) / total, 6) != pooled["models"][model]["pass_at_1_pct"]):
            raise ValueError(f"{model}: archived 7B verdicts differ from the reference tables")
        print(f"Table 2 {model}: {counts}; {sum(counts)}/{total} ({100 * sum(counts) / total:.2f}%)")

    common = GROUPS["common_1342"]
    small = "qwen25_3b_base"
    rows[small] = read_verdicts(directory / "3b-verdicts.csv", (small,), suites=common)[small]
    weights = {model: entry["weight_bytes"] for model, entry in report["models"].items()}
    weights[small] = report["three_b_bf16_reference"]["weight_files_bytes"]
    for model in (small, hub, int4):
        counts = tuple(sum(rows[model][suite].values()) for suite in common)
        total = sum(len(rows[model][suite]) for suite in common)
        if model == small and counts != (56, 192, 276):
            raise ValueError("Archived 3B baseline differs from Table 1")
        print(f"Table 1 {model}: {counts}; {sum(counts)}/{total} ({100 * sum(counts) / total:.2f}%); "
              f"{weights[model] / 2**30:.2f} GiB")
    paired = Counter((compact[s][task], passed) for s in common for task, passed in rows[small][s].items())
    if (paired[True, False], paired[False, True]) != (157, 99):
        raise ValueError("Archived 7B INT4 and 3B BF16: unexpected discordant counts")

    for model in (hub, int4):
        traces = [report["benchmarks"][suite]["models"][model]["generation_telemetry"] for suite in SUITES]
        elapsed = sum(trace["progress"][-1][1] for trace in traces)
        peak = max(batch[2] for trace in traces for batch in trace["progress"])
        aggregate = pooled["models"][model]["generation_telemetry"]
        if (elapsed, peak) != (aggregate["elapsed_seconds"], aggregate["peak_reserved_gib"]):
            raise ValueError(f"{model}: generation traces differ from Table 3")
        print(f"Table 3 {model}: {weights[model]} bytes; {peak:.2f} GiB peak reserved; {elapsed} s")


def verify_base_overlap(matched_base):
    directory = REFERENCE / "code-benchmarks-int4"
    hub_base = read_verdicts(directory / "base-verdicts.csv", ("hub_base",))["hub_base"]
    benchmarks = json.loads((directory / "report.json").read_bytes())["benchmarks"]
    pairs = Counter()
    for suite, rows in hub_base.items():
        if sum(rows.values()) != benchmarks[suite]["models"]["qwen25_7b_base_gptq4"]["passed"]:
            raise ValueError(f"{suite}: Hub baseline verdicts differ from the published count")
        pairs.update((passed, matched_base[suite][task_id]) for task_id, passed in rows.items())
    counts = tuple(pairs[key] for key in ((True, True), (True, False), (False, True), (False, False)))
    if counts != (588, 99, 99, 716):
        raise ValueError(f"Hub and matched base INT4: published paired counts differ: {counts}")
    both, hub_only, matched_only, neither = counts
    print(f"Base INT4 verified: {both + hub_only} Hub and {both + matched_only} matched passes; "
          f"{both} both passed, {hub_only} Hub only, {matched_only} matched only, {neither} both failed")
