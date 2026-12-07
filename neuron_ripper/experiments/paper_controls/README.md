# Воспроизведение сравнений масок и квантизации

Все команды выполняются из корня клона этого репозитория. Архивные вердикты, исходные маски и границы калибровочных текстов входят в Git.

## Пересчитать опубликованные числа на CPU

В окружении Python 3.11 установите NumPy и filelock. Команда `verify` сверяет контрольные суммы масок и пересчитывает числа решённых задач, попарные расхождения и доверительные интервалы из вердиктов по ID. Для телеметрии используются сохранённые замеры. В HumanEval-XL две языковые версии одной задачи остаются вместе при бутстрэп-перевыборке. Проверка выполняется на CPU из файлов в Git.

```sh
python -m pip install numpy==2.4.6 filelock
python -m neuron_ripper.experiments.paper_controls.runner verify
```

| Таблицы | Данные для сверки |
|---|---|
| 1–3 | [Вердикты 3B BF16](../../../references/qwen2.5-7b/code-benchmarks-int4/3b-verdicts.csv), [7B BF16](../../../references/qwen2.5-7b/code-benchmarks-int4/bf16-verdicts.csv), [готовой INT4](../../../references/qwen2.5-7b/code-benchmarks-int4/base-verdicts.csv) и `channel_compute` из [общего CSV](../../../references/qwen2.5-7b/control-verdicts.csv). Размеры весов и журналы батчей находятся в [архивном отчёте](../../../references/qwen2.5-7b/code-benchmarks-int4/report.json). У 3B сохранены только три общих набора. |
| 4 | [Пять исходных масок](../../../references/qwen2.5-7b/channel-selection/report.json), [норма весов](../../../references/qwen2.5-7b/weight-norm/report.json) и [WIFV](../../../references/qwen2.5-7b/wifv/report.json). |
| 5 | [Общая калибровка GPTQ](../../../references/qwen2.5-7b/matched-gptq/report.json) и столбцы `matched_base`, `matched_compute` из общего CSV. |
| 6 | [Два бюджета обрезки](../../../references/qwen2.5-7b/pruning-budget/report.json) и [вердикты при 3 840 удалениях](../../../references/qwen2.5-7b/pruning-budget/verdicts.csv). |

## Получить новые ответы из исходных весов

Понадобятся Python 3.11, Docker с Linux-контейнерами и доступом к NVIDIA GPU. Хост готовит данные и экспортирует BF16 на CPU. Отдельный образ фиксирует версии GPTQModel 2.2.0, PyTorch 2.5.1+cu121, Transformers 4.51.3 и Triton 3.1.0 для квантизации и генерации. Для первого скачивания открытых наборов, базовой модели и сборки образов нужен интернет. Контейнеры GPTQ, генерации и исполнения решений работают с отключённой сетью.

```sh
python -m pip install -r requirements-qwen.txt numpy==2.4.6 pyarrow==26.0.1 tokenizers==0.22.2
docker build -t neuron-ripper-gptq:2.2.0 neuron_ripper/experiments/paper_controls
python -m neuron_ripper.experiments.paper_controls.runner run --control channels
python -m neuron_ripper.experiments.paper_controls.runner run --control matched
```

Группа `channels` воспроизводит пять исходных масок таблицы 4, группа `matched` — оба варианта таблицы 5. Каждая модель получает все 1 502 запроса, один жадный ответ на запрос и те же тесты. В опубликованной таблице 4 строка `compute` использует архивные ответы. Команда получает для неё свежую генерацию. В таблице 5 исходная и обрезанная модели обе квантуются заново. Исходные веса всех вариантов взяты из `Qwen/Qwen2.5-7B` ревизии `d149729398750b98c0af14eb82c78cfe92750796`.

Для дополнительной строки таблицы 4 используется тот же словарь и та же ширина FFN. В каждом слое правило `norm` удаляет 1 920 каналов с наименьшей L2-нормой столбца `down_proj`. Норма вычисляется в FP32 по исходным весам BF16. При равной норме первым удаляется канал с меньшим исходным ID. Команда `profile` повторяет выбор на CPU и сверяет все 53 760 индексов. Команда `run` экспортирует один чекпойнт по этой маске и проверяет его на тех же 1 502 запросах. Для BF16 и INT4 этого варианта на выходном диске нужно около 17 ГиБ. [Протокол основного сравнения](../../../references/qwen2.5-7b/weight-norm/protocol.json).

```sh
python -m neuron_ripper.experiments.paper_controls.runner profile --control norm --output runs/weight-norm-3070
python -m neuron_ripper.experiments.paper_controls.runner run --control norm --output runs/weight-norm-3070
```

### WIFV

Сравниваем дисперсию активаций со вторым моментом на тех же 8 079 позициях эталонного решения из 128 примеров MBPP-train. WIFV умножает выборочную дисперсию канала на сумму квадратов его столбца `down_proj`. Оба множителя и оценка вычисляются в FP64. Удаляем по 1 920 каналов с наименьшими значениями в каждом из 28 слоёв. Каналы с равными оценками упорядочиваем по исходному ID. Из FLAP здесь используется только правило ранжирования. Словарь, равный послойный бюджет и квантизация совпадают с архивным `compute`. Основной показатель — парная разность WIFV минус `compute` на 542 задачах написания программ. [Зафиксированный до профилирования протокол](../../../references/qwen2.5-7b/wifv/protocol.json).

Опубликованные [1 502 вердикта WIFV](../../../references/qwen2.5-7b/wifv/verdicts.csv) и [парное сравнение с архивным `compute`](../../../references/qwen2.5-7b/wifv/report.json) проверяются командой `verify` на CPU. Для повторения на RTX 3070 маска хранится в Git, GPTQ-входы и пять файлов запросов — в `runs/wifv-3070/`. Команды PowerShell выполняются из корня проекта с локальными весами и этими входами.

```powershell
$python = '.\.venv\Scripts\python.exe'
$runner = 'neuron_ripper.experiments.paper_controls.runner'
$base = 'weights/Qwen/Qwen2.5-7B/d149729398750b98c0af14eb82c78cfe92750796'
foreach ($stage in 'export', 'quantize', 'generate', 'score', 'publish') {
    & $python -m $runner $stage --control wifv --base $base --output runs/wifv-3070
    if ($LASTEXITCODE -ne 0) { throw "Ошибка на этапе $stage" }
}
```

Для воспроизведения на другой машине после установки зависимостей используйте опубликованную маску с `run`. Команда `profile` нужна для независимой проверки самого отбора каналов.

```sh
python -m neuron_ripper.experiments.paper_controls.runner profile --control wifv --output runs/wifv-3070
python -m neuron_ripper.experiments.paper_controls.runner run --control wifv --output runs/wifv-3070
python -m neuron_ripper.experiments.paper_controls.runner publish --control wifv --output runs/wifv-3070
```

### Бюджет 3 840 каналов

Для бюджета 3 840 выберите группу `budget`. Она включает `budget_compute` и `budget_norm`. Каждая модель сохраняет 15 104 канала FFN в слое и 6 078 797 312 параметров. Опубликованные индексы лежат рядом с [протоколом сравнения бюджетов](../../../references/qwen2.5-7b/pruning-budget/protocol.json). Для строки `budget_compute` использован полный профиль MBPP с RTX 3070. Все удаления исходной маски `compute` с RTX 3090 входят в новую маску. Для пересчёта самого профиля `compute` нужна CUDA на хосте. Обычный запуск в Docker использует точные опубликованные индексы.

```sh
python -m neuron_ripper.experiments.paper_controls.runner run --control budget --output runs/channels-3840-3070
```

### Хранение и продолжение прогона

Для совместного запуска `channels` и `matched` с нуля в каталоге `--output` потребуется около 93 ГиБ. В него входят пять обрезанных BF16 примерно по 12,4 ГиБ каждая и семь экспортов INT4 примерно на 30,4 ГиБ суммарно. Исходная BF16 занимает ещё 14,2 ГиБ в кэше Hugging Face. На Linux-диске Docker для рабочего FP16 и промежуточных активаций требуется около 31 ГиБ дополнительно к образам. Данные и модели на другом диске можно задать параметрами `--output`, `--base PATH` и `--wikitext FILE.parquet`. Локальные входы проверяются по SHA-256. Для одного варианта укажите, например, `--variant channel_full`.

Перед экспортом runner проверяет свободное место выходного тома для выбранных моделей с учётом уже записанных. BF16 и INT4 появляются под конечными именами лишь после завершения этапа. Повторный запуск проверяет готовые чекпойнты и продолжает генерацию с записанных ответов. После паузы активное время генерации складывается из времён от старта каждого отрезка до записи его последнего батча. Время простоя, загрузки модели и прерванного батча без сохранённых ответов исключается. Если границы отрезков в журнале расходятся, полное время остаётся неизвестным. Пик VRAM берётся по всем записанным батчам.

По умолчанию результаты находятся в `runs/paper-controls/`. В `code/generations/` записаны новые ответы, в `code/scores/` — их оценка по ID, в `code/comparison-channels.json` и `code/comparison-matched.json` — групповые отчёты. Чтобы повторить отдельную операцию, замените `run` на `prepare`, `export`, `quantize`, `generate` или `score` с тем же каталогом. `prepare` восстанавливает калибровочные входы и пять файлов запросов. `export` подготавливает BF16-веса заданных масок. SHA-256 входных JSONL, индексов и запросов сверяются с опубликованными. Новый экспорт может иметь другую разбивку на шарды; хеши его файлов, резерв памяти, время и pass@1 измеряются для конкретного повтора.

### Маски и калибровка

- **Таблица 4.** Веса используют общий словарь из 98 944 позиций. В каждом из 28 слоёв удалены 1 920 из 18 944 каналов. Файл [masks.npz](../../../references/qwen2.5-7b/channel-selection/masks.npz) хранит измеренные `compute` и `full` как битовые карты, младший бит соответствует меньшему ID. Для трёх случайных масок runner повторяет `random.Random(seed).sample` по слоям по возрастанию с seed 0, 1 и 2. Входы GPTQ — 128 окон по 2 048 токенов, взятых с seed 0 из **непрерывно** токенизированного WikiText-2 train.
- **Таблица 5.** Исходная модель и физически обрезанная `compute` получают одинаковые 128 текстовых отрывков в одном порядке. Символьные границы отрывков и хеш Parquet закреплены в [отчёте](../../../references/qwen2.5-7b/matched-gptq/report.json). Каждый отрывок кодируется собственным токенизатором без усечения. Получается 260 648 и 262 145 токенов соответственно.
- **Проверить сам выбор каналов на MBPP.** Команда ниже повторяет BF16-профилирование по слоям на CUDA, сохраняет новые индексы в `reprofiled-masks.npz` и печатает число замен относительно опубликованных. Для неё нужен PyTorch с CUDA и BF16 на **хосте**. Архивный пересчёт на RTX 3070 использовал PyTorch 2.15.0+cu132 и Transformers 4.57.6. Отличались 155 из 53 760 удалений исходной маски `compute` с RTX 3090. Обычный `run` восстанавливает точные опубликованные маски на любой карте. [MBPP, ID и ревизии](../../../data/calibration/mbpp-train/README.md) · [Ревизии пяти тестовых наборов и оценщиков](../code_benchmarks/README.md).

```sh
python -m neuron_ripper.experiments.paper_controls.runner profile
```
