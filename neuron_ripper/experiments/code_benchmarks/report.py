"""Compare paired first-attempt verdicts across Qwen checkpoints."""

import csv
import hashlib
import json
import random
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from neuron_ripper.storage import PROJECT_ROOT

from . import (
    BASELINE_1_5B, BASE_1_5B_MODEL, BASE_1_5B_REVISION, BASE_1_5B_SHA256,
    MBPP_JOINT, MBPP_MODELS, MBPP_SUFFIX, selected_comparison,
)


DATASETS = {
    "humaneval_plus": "HumanEval+",
    "mbpp_plus": "MBPP+",
    "cruxeval_o": "CRUXEval-O",
}
MODELS = {
    "baseline": "Исходная",
    "vocab_only": "Словарь",
    "joint_1536_broad": "Словарь + MLP",
}
SIZE_COMPARISON = {BASELINE_1_5B: "Исходная Qwen2.5-1.5B", "joint_1536_broad": "Сжатая Qwen2.5-3B"}
BOOTSTRAP_REPLICATES = 10_000
SEED = 2026
DEFAULT_RUN = PROJECT_ROOT / "runs" / "code-bench-3b"


def read_tasks(path, *, field=None):
    rows = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_num, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row.get("task_id")
            if type(task_id) not in (str, int) or not str(task_id).strip():
                raise ValueError(f"{path}:{line_num}: invalid task_id {task_id!r}")
            task_id = str(task_id)
            if task_id in rows:
                raise ValueError(f"{path}:{line_num}: duplicate task_id {task_id!r}")
            if field == "passed" and type(row.get("passed")) is not bool:
                raise ValueError(f"{path}:{line_num}: expected a boolean passed for {task_id!r}")
            value = row.get(field) if field else None
            if field == "stop_reason" and not isinstance(value, str):
                value = "<missing>" if value is None else repr(value)
            rows[task_id] = value
    if not rows:
        raise ValueError(f"{path}: empty input")
    return rows


def compare_pair(before, after):
    retained = sum(before[key] and after[key] for key in before)
    lost = sum(before.values()) - retained
    gained = sum(after.values()) - retained
    total = len(before)
    differences = [int(after[key]) - int(value) for key, value in before.items()]
    # Resample whole task pairs so identical outcomes cancel in every resample.
    rng = random.Random(SEED)
    deltas = sorted(
        100 * sum(rng.choices(differences, k=total)) / total
        for _ in range(BOOTSTRAP_REPLICATES)
    )
    tail_count = BOOTSTRAP_REPLICATES // 40
    return {
        "retained": retained,
        "lost": lost,
        "gained": gained,
        "failed_both": total - retained - gained - lost,
        "retention_pct": 100 * retained / (retained + lost) if retained + lost else None,
        "delta_pp": 100 * (gained - lost) / total,
        "delta_ci95_pp": [deltas[tail_count - 1], deltas[-tail_count - 1]],
    }


def compare_dataset(run_dir, dataset, models=MODELS):
    expected = read_tasks(run_dir / "data" / f"{dataset}.jsonl")
    variants = {}
    stops = {}
    for model in models:
        path = run_dir / "scores" / dataset / f"{model}.jsonl"
        scores = read_tasks(path, field="passed")
        if scores.keys() != expected.keys():
            missing = sorted(expected.keys() - scores.keys())
            extra = sorted(scores.keys() - expected.keys())
            raise ValueError(
                f"{path}: expected {len(expected)} tasks; missing {len(missing)} "
                f"{missing[:5]}, unexpected {len(extra)} {extra[:5]}"
            )
        variants[model] = scores
        generation_path = run_dir / "generations" / dataset / f"{model}.jsonl"
        reasons = read_tasks(generation_path, field="stop_reason")
        if reasons.keys() != expected.keys():
            raise ValueError(f"{generation_path}: generation IDs do not match the dataset")
        counts = Counter(reasons.values())
        stops[model] = {
            "counts": dict(counts),
            "passed_at_length_limit": sum(scores[key] for key, reason in reasons.items() if reason == "length"),
        }

    n = len(expected)
    solved = {name: sum(values.values()) for name, values in variants.items()}
    rows = []
    counts = Counter()
    for task_id in expected:
        outcome = {m: int(variants[m][task_id]) for m in models}
        pattern = "".join(str(value) for value in outcome.values())
        counts[pattern] += 1
        rows.append({"dataset": dataset, "task_id": task_id, **outcome})
    pairs = {
        f"{first}__{second}": compare_pair(variants[first], variants[second])
        for first, second in combinations(models, 2)
    }
    return {
        "n": n,
        "solved": solved,
        "pass_at_1_pct": {name: 100 * count / n for name, count in solved.items()},
        "pairs": pairs,
        "generation_stops": stops,
        "patterns": {"".join(bits): counts["".join(bits)] for bits in product("01", repeat=len(models))},
    }, rows


def load_reference_checks(run_dir, evalplus_revision, datasets):
    checks = {}
    for dataset in ("humaneval_plus", "mbpp_plus"):
        if dataset not in datasets:
            continue
        checks[dataset] = {}
        for mode in ("gold_raw", "gold"):
            relative = Path("tools/evalplus_logs") / f"{dataset}-{mode}.metadata.json"
            path = run_dir / relative
            if not path.is_file():
                continue
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("evalplus_commit") == evalplus_revision:
                checks[dataset][mode] = {
                    "passed": metadata["passed"],
                    "total": metadata["total"],
                    "rejected": metadata.get("rejected", []),
                    "path": relative.as_posix(),
                }
    return checks


def batches(marker):
    schedule = marker.get("batch_schedule")
    if schedule is None:
        schedule = [{"items": marker["rows"], "size": marker["batch_size"]}]
    widths = []
    for segment in schedule:
        n, size = segment["items"], segment["size"]
        if n < 0 or size < 1:
            raise ValueError(f"Invalid batch schedule: {schedule}")
        widths.extend(min(size, n - i) for i in range(0, n, size))
    if sum(widths) != marker["rows"]:
        raise ValueError(f"Batch schedule does not cover the dataset: {schedule}")
    return widths


def load_protocol(run_dir, datasets, models=MODELS):
    releases = {}
    if datasets.keys() - {"cruxeval_o"}:
        releases = json.loads((run_dir / "data/evalplus_metadata.json").read_text(encoding="utf-8"))
    crux_revision = None
    for path, key in (("data/cruxeval_metadata.json", "revision"), ("tools/cruxeval_upstream_tree.json", "sha")):
        manifest = run_dir / path
        if manifest.is_file():
            crux_revision = json.loads(manifest.read_text(encoding="utf-8"))[key]
            break
    evalplus_revisions = set()
    markers = {}
    for dataset, result in datasets.items():
        manifest_hash = hashlib.sha256((run_dir / "data" / f"{dataset}.jsonl").read_bytes()).hexdigest()
        markers[dataset] = {}
        for model in models:
            path = run_dir / "generations" / dataset / f"{model}.done"
            marker = json.loads(path.read_text(encoding="utf-8"))
            if (marker["task"], marker["rows"], marker["dataset_sha256"]) != (dataset, result["n"], manifest_hash):
                raise ValueError(f"{path}: completion marker does not match the evaluated dataset")
            if model == MBPP_JOINT and (marker.get("variant") != MBPP_JOINT or not marker.get("checkpoint_sha256")):
                raise ValueError(f"{path}: expected a fingerprinted {MBPP_JOINT} generation")
            score_path = run_dir / "scores" / dataset / f"{model}.jsonl"
            scorer_path = score_path.with_suffix(".metadata.json")
            if dataset != "cruxeval_o" or model in (BASELINE_1_5B, MBPP_JOINT) or scorer_path.is_file():
                scorer = json.loads(scorer_path.read_text(encoding="utf-8"))
                if (scorer["total"], scorer["passed"]) != (result["n"], result["solved"][model]):
                    raise ValueError(f"{scorer_path}: counts do not match the saved verdicts")
                if scorer["generation_sha256"] != hashlib.sha256(path.with_suffix(".jsonl").read_bytes()).hexdigest():
                    raise ValueError(f"{scorer_path}: scored generations differ from the current file")
                if "scores_sha256" in scorer and scorer["scores_sha256"] != hashlib.sha256(score_path.read_bytes()).hexdigest():
                    raise ValueError(f"{scorer_path}: verdict file differs from its recorded hash")
                if dataset == "cruxeval_o":
                    if not crux_revision or scorer["revision"] != crux_revision:
                        raise ValueError(f"{scorer_path}: CRUXEval scorer revision differs from the dataset revision")
                    if scorer["dataset_sha256"] != manifest_hash:
                        raise ValueError(f"{scorer_path}: CRUXEval prompts differ from the scored dataset")
                    if "scores_sha256" not in scorer:
                        raise ValueError(f"{scorer_path}: missing CRUXEval verdict hash")
                else:
                    evalplus_revisions.add(scorer["evalplus_commit"])
            markers[dataset][model] = marker
        if BASELINE_1_5B in models:
            small = markers[dataset][BASELINE_1_5B]
            if (small.get("model_id"), small.get("revision"), small.get("checkpoint_sha256")) != (
                    BASE_1_5B_MODEL, BASE_1_5B_REVISION, BASE_1_5B_SHA256):
                raise ValueError(f"{dataset}: 1.5B marker does not identify the pinned baseline checkpoint")
        if models != MODELS:
            reference = next(iter(markers[dataset].values()))
            for model, marker in markers[dataset].items():
                for setting in ("generation", "max_new_tokens", "stop_strings", "dtype"):
                    if reference[setting] != marker[setting]:
                        raise ValueError(f"{dataset}/{model}: checkpoints use different generation settings for {setting}")
                if batches(reference) != batches(marker):
                    raise ValueError(f"{dataset}/{model}: checkpoints use different generation batch schedules")
    if models != MODELS:
        for model in models:
            hashes = {runs[model].get("checkpoint_sha256") for runs in markers.values()}
            if len(hashes - {None, ""}) > 1:
                raise ValueError(f"Selected datasets were evaluated on different checkpoints for {model}")
    if len(evalplus_revisions) > 1:
        raise ValueError(f"EvalPlus scorers used incompatible revisions: {sorted(evalplus_revisions)}")
    evalplus_revision = next(iter(evalplus_revisions), None)
    architecture = {}
    for model in models:
        model_markers = [variants[model] for variants in markers.values()]
        marker = next(
            (item for item in model_markers if {"vocab_size", "intermediate_size"}.issubset(item)),
            model_markers[0],
        )
        config = marker
        source = "generation"
        if not {"vocab_size", "intermediate_size"}.issubset(marker):
            path = Path(marker["checkpoint"]) / "config.json" if marker.get("checkpoint") else None
            config = json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {}
            source = "checkpoint_config" if config else None
        architecture[model] = {
            "parameters": marker["parameters"],
            "vocab_size": config.get("vocab_size"),
            "intermediate_size": config.get("intermediate_size"),
            "source": source,
        }
    return {
        "evalplus_releases": releases,
        "evalplus_revision": evalplus_revision,
        "cruxeval_revision": crux_revision,
        "generations": markers,
        "architecture": architecture,
        "reference_checks": load_reference_checks(run_dir, evalplus_revision, datasets),
        "reference_note": (run_dir / "tools/evalplus-validation.md").is_file(),
    }


def render_protocol(protocol, models=MODELS):
    markers = protocol["generations"]
    releases = protocol["evalplus_releases"]
    revision = protocol["cruxeval_revision"]
    evalplus_revision = protocol["evalplus_revision"]
    runtimes = sorted({
        f"{run['gpu']}, {run['dtype']}, PyTorch {run['torch']}, Transformers {run['transformers']}"
        for variants in markers.values() for run in variants.values()
    })
    batch_sizes = set()
    for variants in markers.values():
        for marker in variants.values():
            if "batch_schedule" in marker:
                batch_sizes.update(item["size"] for item in marker["batch_schedule"])
            else:
                batch_sizes.add(marker["batch_size"])
    lines = [
        "## Модели и методика",
        "",
        "| Модель | Параметры | Позиций в словаре | Каналов MLP в слое |",
        "|---|---:|---:|---:|",
    ]
    for model, arch in protocol["architecture"].items():
        values = [arch["parameters"], arch["vocab_size"], arch["intermediate_size"]]
        cells = ["—" if value is None else f"{value:,}".replace(",", " ") for value in values]
        lines.append(f"| {models[model]} | " + " | ".join(cells) + " |")
    if any(arch["source"] == "checkpoint_config" for arch in protocol["architecture"].values()):
        lines += ["", "Для старых записей размеры слоёв и словаря прочитаны из конфигураций локальных чекпойнтов."]
    if "joint_1536_broad" in models and BASELINE_1_5B in models:
        missing = [DATASETS[task] for task, runs in markers.items() if not runs["joint_1536_broad"].get("checkpoint_sha256")]
        if missing:
            lines += ["", "В старых записях генерации сжатой 3B (broad) отсутствует SHA-256 чекпойнта "
                      f"для {', '.join(missing)}."]
    lines += [
        "",
        "Каждая базовая модель напрямую продолжала текст промпта с собственным токенизатором. "
        "Для каждой задачи брали один ответ жадного декодирования. Вычисления выполнены на CUDA "
        f"({', '.join(runtimes)}). Заданные размеры батчей по всем сериям — "
        f"{', '.join(str(size) for size in sorted(batch_sizes))}. "
        "Настройки отдельных серий записаны рядом с ответами. [Параметры генерации](generations/)",
        "",
        "| Набор | Шаблон | Лимит новых токенов |",
        "|---|---|---:|",
    ]
    for dataset, variants in markers.items():
        if dataset == "cruxeval_o":
            label = (
                f"[CRUXEval-O, {revision[:8]}](https://github.com/facebookresearch/cruxeval/tree/{revision})"
                if revision else "[CRUXEval-O](https://github.com/facebookresearch/cruxeval)"
            )
            prompt = "Предсказание результата функции, два демонстрационных примера"
        else:
            release = releases[dataset]
            label = f"[{DATASETS[dataset]} {release['version']}]({release['url']})"
            prompt = "Дополнение Python-функции, без демонстрационных примеров"
        limits = {name: marker["max_new_tokens"] for name, marker in variants.items()}
        text = str(next(iter(limits.values()))) if len(set(limits.values())) == 1 else ", ".join(
            f"{models[m]} {limit}" for m, limit in limits.items()
        )
        lines.append(f"| {label} | {prompt} | {text} |")
    if evalplus_revision:
        lines += [
            "",
            "При оценке задач EvalPlus табуляцию в сгенерированном продолжении заменяли четырьмя "
            "пробелами. Официальный фильтр EvalPlus извлекал код для указанной в задании функции. "
            "Решение засчитывали при прохождении и исходных, и расширенных тестов в изолированном "
            f"контейнере. Использован оценщик EvalPlus ревизии `{evalplus_revision}`. "
            f"[Код оценщика](https://github.com/evalplus/evalplus/tree/{evalplus_revision})",
        ]
    for dataset, checks in protocol["reference_checks"].items():
        controls = []
        for mode, desc in (("gold_raw", "до фильтрации"), ("gold", "после фильтрации")):
            if mode in checks:
                data = checks[mode]
                controls.append(f"{desc} [{data['passed']}/{data['total']}]({data['path']})")
        if controls:
            lines += ["", f"Контроль эталонов {DATASETS[dataset]} — " + ", ".join(controls) + "."]
        rejected = checks.get("gold", {}).get("rejected", [])
        if rejected:
            ids = ", ".join(f"`{task_id}`" for task_id in rejected)
            lines.append(f"Эталонные решения с ошибкой после фильтрации — {ids}. В оценку моделей входят все задачи набора.")
    if evalplus_revision and protocol["reference_note"]:
        lines += ["", "[Подробности проверки эталонов](tools/evalplus-validation.md)"]
    if "cruxeval_o" in markers:
        lines += ["", "Для CRUXEval-O из ответа извлекали предсказанное значение. Совпадение с эталоном проверяли "
                  "Python-выражением по правилам авторов. [Методика CRUXEval](https://github.com/facebookresearch/cruxeval)"]
    lines += [
        "",
        "[Ответы моделей до фильтрации и параметры генерации](generations/) · "
        "[Вердикты по каждому ответу](scores/) · [Промпты и версии наборов](data/)",
    ]
    return lines


def render_report(datasets, protocol, models=MODELS, suffix=""):
    cross_size = BASELINE_1_5B in models
    title = "Сравнение моделей на задачах программирования"
    interpretation = "Каждая пара сравнивается по первым ответам на одни и те же задания."
    if models == MBPP_MODELS:
        title = "Калибровка каналов Qwen2.5-3B на MBPP train и broad"
    elif models == SIZE_COMPARISON:
        title = "Исходная Qwen2.5-1.5B и сжатая Qwen2.5-3B на одних задачах"
        interpretation = ("Чекпойнты получены из двух разных исходных моделей. Разница показывает, "
                          "сколько задач дополнительно решает каждый вариант при своём числе параметров.")
    elif models == MODELS:
        title = "Сохранение решений Qwen2.5-3B после сжатия"
        interpretation = ("Переход от исходной модели к варианту «Словарь» измеряет эффект сокращения словаря. "
                          "Переход от «Словарь» к «Словарь + MLP» измеряет эффект дополнительного среза "
                          "каналов MLP при уже сокращённом словаре.")
    headers = " | ".join(models.values())
    number_columns = "---:|" * len(models)
    lines = [
        f"# {title}",
        "",
        "В каждой ячейке указаны число верных решений с первой попытки и их доля.",
        "",
        f"| Набор | Задач | {headers} |",
        f"|---|---:|{number_columns}",
    ]
    for dataset, result in datasets.items():
        cells = [
            f"{result['solved'][m]} ({result['pass_at_1_pct'][m]:.1f}%)" for m in models
        ]
        lines.append(f"| {DATASETS[dataset]} | {result['n']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Совпадения и расхождения по задачам" if cross_size else "## Какие решения сохранились",
        "",
        "Доля общих решений берётся от числа задач, решённых первой моделью в паре. "
        "Разница долей верных ответов (вторая модель минус первая) указана в процентных пунктах.",
        "",
        "| Набор | Сравнение | Решили обе | Доля общих от первой | Только первая | "
        "Только вторая | Разница, п. п. | 95% интервал, п. п. |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, result in datasets.items():
        for first, second in combinations(models, 2):
            pair = result["pairs"][f"{first}__{second}"]
            low, high = pair["delta_ci95_pp"]
            retention = pair["retention_pct"]
            retention_text = "—" if retention is None else f"{retention:.1f}%"
            lines.append(
                f"| {DATASETS[dataset]} | {models[first]} → {models[second]} | "
                f"{pair['retained']} | {retention_text} | {pair['lost']} | {pair['gained']} | "
                f"{pair['delta_pp']:+.1f} | [{low:+.1f}, {high:+.1f}] |"
            )
    lines += [
        "",
        interpretation,
        "",
        "95% интервал разницы долей рассчитан парным процентильным бутстрэпом по задачам "
        f"набора ({BOOTSTRAP_REPLICATES:,} выборок, seed {SEED}). "
        "Он отражает изменчивость состава задач. При одинаковом исходе разницы для каждой "
        "задачи границы совпадают.",
        "",
        f"Вердикты по каждой задаче находятся в [paired{suffix}.csv](paired{suffix}.csv), "
        f"числа по всем сочетаниям вердиктов — в [comparison{suffix}.json](comparison{suffix}.json).",
        "",
    ]
    lines += [
        "## Ответы, дошедшие до лимита генерации",
        "",
        "В каждой ячейке указано, сколько ответов достигло лимита новых токенов, "
        "и в скобках — сколько из них зачтено.",
        "",
        f"| Набор | {headers} |",
        f"|---|{number_columns}",
    ]
    unknowns = []
    for dataset, result in datasets.items():
        cells = []
        for model, detail in result["generation_stops"].items():
            counts = detail["counts"]
            cells.append(f"{counts.get('length', 0)} ({detail['passed_at_length_limit']})")
            for reason in sorted(counts.keys() - {"length", "text_stop", "eos"}):
                unknowns.append(f"{DATASETS[dataset]}, {models[model]}, `{reason}` — {counts[reason]}")
        lines.append(f"| {DATASETS[dataset]} | " + " | ".join(cells) + " |")
    if unknowns:
        lines += ["", "Причина остановки отсутствует или неизвестна в следующих случаях. " + ". ".join(unknowns) + "."]
    lines += [
        "",
        "Для этих ответов известно качество при указанном лимите. Чтобы измерить эффект его "
        "увеличения, потребовался бы отдельный прогон.",
        "",
    ]
    return "\n".join(lines + render_protocol(protocol, models) + [""])


def add_report_arguments(parser):
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, metavar="DIR", help="Directory holding data, generations and scores")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--variants", choices=MBPP_MODELS, nargs="+", default=None,
                       help=f"Compare selected model variants. The historical comparison uses {', '.join(MODELS)}")
    modes.add_argument("--compare-1-5b", action="store_true", default=False, help="Compare unpruned 1.5B with the joint 3B checkpoint")
    modes.add_argument("--mbpp-calibrated", action="store_true", default=False, help="Compare the MBPP compute surgery against broad, vocab-only and both baselines")
    parser.add_argument("--tasks", choices=DATASETS, nargs="+", default=None,
                        help="Limit a comparison to selected datasets. Omit to include all three")
    parser.set_defaults(action=lambda args: write_report(args.run_dir, variants=args.variants, tasks=args.tasks,
                                                        compare_1_5b=args.compare_1_5b, mbpp_calibrated=args.mbpp_calibrated))


def write_report(run_dir, *, variants=None, tasks=None, compare_1_5b=False, mbpp_calibrated=False):
    """Write paired scores and the Markdown summary for the requested model set."""
    if tasks and not (compare_1_5b or mbpp_calibrated or variants):
        raise ValueError("--tasks requires --variants, --compare-1-5b or --mbpp-calibrated")
    if variants:
        models, suffix = selected_comparison(variants)
    elif mbpp_calibrated:
        models, suffix = MBPP_MODELS, MBPP_SUFFIX
    elif compare_1_5b:
        models, suffix = SIZE_COMPARISON, "_1_5b_vs_joint"
    else:
        models, suffix = MODELS, ""
    tasks = [key for key in DATASETS if not tasks or key in tasks]
    if len(tasks) < len(DATASETS):
        suffix += "_" + "_".join(tasks)
    datasets = {}
    all_rows = []
    for dataset in tasks:
        datasets[dataset], rows = compare_dataset(run_dir, dataset, models)
        all_rows.extend(rows)
    protocol = load_protocol(run_dir, datasets, models)
    report = {
        "models_in_pattern_order": tuple(models),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": SEED,
        "datasets": datasets,
        "protocol": protocol,
    }
    with TemporaryDirectory(dir=run_dir) as temporary:
        stage = Path(temporary)
        (stage / f"comparison{suffix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / f"summary{suffix}.md").write_text(render_report(datasets, protocol, models, suffix), encoding="utf-8")
        with (stage / f"paired{suffix}.csv").open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=["dataset", "task_id", *models])
            writer.writeheader()
            writer.writerows(all_rows)
        for generated in stage.iterdir():
            generated.replace(run_dir / generated.name)
    print(run_dir / f"summary{suffix}.md")
