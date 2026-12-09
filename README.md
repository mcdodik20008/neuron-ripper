# Neuron Ripper — сжатие и оценка плотных языковых моделей

Проект физически удаляет каналы MLP из весов Qwen, Llama и Gemma. Каналы выбираются по активациям на проверенных решениях из обучающей части MBPP. Исходную и сжатую модели можно сравнить на Wikipedia и публичных бенчмарках.

[Передача проекта следующему агенту](README_AGENT.md) — устройство экспериментов, проверенные результаты, расположение весов и команды продолжения работы.

В статье сравниваются семь масок при удалении 1 920 каналов на слой, исходная и обрезанная 7B при единой калибровке GPTQ и два правила отбора при 3 840 удалениях. [Статья о Qwen2.5-7B](article/main.pdf) · [English version](article/main-en.pdf) · [Инструкция по воспроизведению на CPU и GPU](neuron_ripper/experiments/paper_controls/README.md) · [Библиография в формате BibTeX](article/references.bib).

**WIFV и архивный `compute` на RTX 3070.** При 1 920 удалениях на слой, одинаковых 128 окнах GPTQ и размере весов 4,20 ГиБ WIFV решила **245/542 (45,20%)** задач HumanEval+ и MBPP+, `compute` — **261/542 (48,15%)**. Только WIFV решила 37 задач, только `compute` — 53. Парная разность составила −2,95 п. п. (95%-й интервал от −6,27 до +0,37 п. п.). Интервал допускает преимущество каждого из правил. На всех 1 502 запросах итог — **635 (42,28%)** у WIFV и **640 (42,61%)** у `compute`. [Вердикты по ID](references/qwen2.5-7b/wifv/verdicts.csv) · [Отчёт и интервалы по наборам](references/qwen2.5-7b/wifv/report.json) · [Протокол](references/qwen2.5-7b/wifv/protocol.json).

## Воспроизведение таблиц статьи

Фиксированная версия кода и данных — [коммит `f1bb9bfe25e5`](https://github.com/mcdodik20008/neuron-ripper/tree/f1bb9bfe25e5720fb8554c5afa8bd4771b58b2c0). Используйте этот коммит для сверки с числами статьи.

Из корня репозитория в чистом окружении Python 3.11 выполните две команды. Они пересчитают pass@1, сверят парные интервалы из вердиктов по ID и восстановят сводные замеры из архивных данных. Для этой проверки не нужны веса, CUDA и Docker.

```sh
python -m pip install numpy==2.4.6 filelock
python -m neuron_ripper.experiments.paper_controls.runner verify
```

[Источники для каждой таблицы и запуск на GPU](neuron_ripper/experiments/paper_controls/README.md).

## Установка

Выполняйте команды из корня репозитория в окружении Python 3.11.

**Windows, PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux и macOS**

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

Установите зависимости и проверьте доступные команды. Для запуска на GPU нужна сборка PyTorch с поддержкой вашего устройства.

```sh
python -m pip install -r requirements-qwen.txt
python -m neuron_ripper --help
```

Если у вас есть офлайн-архив исходной Qwen2.5-0.5B, команда импорта распакует веса в `weights/` и выведет путь к чекпойнту. Этот путь можно передать в `--models` при оценке.

```sh
python -m neuron_ripper import-weights qwen-0.5b-offline.zip --model-id Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
```

## Калибровка и сжатие

Команда `joint-surgery` поддерживает плотные текстовые декодеры Qwen2/2.5, Qwen3, Llama, Gemma, Gemma 2 и Gemma 3. Для Qwen2/2.5 с байтовым BPE сохраняется прежний опыт с сокращением словаря. Для Qwen3, Llama и Gemma эксперимент сохраняет исходный токенизатор и изменяет ширину MLP. Из мультимодального чекпойнта Gemma 3 загружается и экспортируется только текстовая часть. Для калибровки в репозиторий включены 128 пар «условие → решение на Python» из обучающей части Google MBPP. [Подготовка корпуса и пример запуска](data/calibration/mbpp-train/README.md).

После сжатия модели можно сравнить по перплексии на русской и английской выборке Wikimedia Wikipedia. Команда `python -m neuron_ripper.datasets.wikipedia evaluation` сохраняет выборку в `data/wiki_eval.json`. Для дополнительной калибровки `broad` подготовьте `data/wiki_cal.json` командой с аргументом `calibration`. Эти выборки не требуются для таблиц статьи.

### Выбор модели для одной GPU

| VRAM | Модель для первого прогона | Оценка памяти под веса в BF16 |
|---|---|---:|
| 24 ГиБ | [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) или [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) | около 15 ГиБ |
| 24 ГиБ | [Gemma 2 9B](https://huggingface.co/google/gemma-2-9b) | около 17 ГиБ |
| 48 ГиБ | [Gemma 3 12B](https://huggingface.co/google/gemma-3-12b-pt) | около 22 ГиБ для полной модели, текстовый декодер меньше |
| 48 ГиБ | [Qwen3-14B-Base](https://huggingface.co/Qwen/Qwen3-14B-Base) | около 28 ГиБ |

Оценки рассчитаны по числу параметров и двум байтам на параметр. Активации, KV-кэш и рабочие тензоры требуют дополнительной VRAM. При срезе на CUDA новые проекции собираются в оперативной памяти компьютера. Для первого замера на своей карте используйте один пример в батче и короткий публичный тест.

```sh
python -m pip install lm-eval accelerate
python -m neuron_ripper standard-benchmarks --models baseline=Qwen/Qwen3-8B-Base --tasks arc_easy --limit 5 --device cuda --dtype bfloat16 --batch-size 1
```

Для калибровки и сохранения сжатой модели укажите скачанный каталог Hugging Face или ID модели. Для старых чекпойнтов с токенизатором только в формате SentencePiece могут понадобиться `sentencepiece` и `protobuf`. Следующий запуск удаляет 512 каналов в каждом слое. Параметр `--ppl-batch-size` задаёт батч для перплексии. Встроенный замер скорости отдельно использует батчи 1 и 8 при генерации.

```sh
python -m neuron_ripper joint-surgery --model Qwen/Qwen3-8B-Base --count 512 --device cuda --dtype bfloat16 --ppl-batch-size 1
```

## Оценка моделей

**Общие способности.** Команда `standard-benchmarks` использует библиотеку lm-evaluation-harness. Набор `paper_core` включает ARC Easy, ARC Challenge, HellaSwag, WinoGrande и русскую часть Belebele. Короткий прогон на CPU проверяет загрузку модели и подсчёт метрик на пяти заданиях из каждого набора.

```sh
python -m pip install lm-eval accelerate
python -m neuron_ripper standard-benchmarks --models baseline=Qwen/Qwen2.5-0.5B --preset paper_core --device cpu --dtype float32 --batch-size 1 --limit 5
```

Для полного сравнения уберите `--limit 5` и добавьте к `--models` вторую пару вида `pruned=путь/к/чекпойнту`. Первая модель служит базовой. Результаты по каждому набору сохраняются в `summary.md` и `report.json` в каталоге прогона под `runs/benchmarks/`.

**Программирование.** Команда `python -m neuron_ripper.experiments.code_benchmarks.runner core` сравнивает исходную и сжатую Qwen2.5-3B на HumanEval+, MBPP+ и CRUXEval-O. Этап `xl` сравнивает решения одних и тех же задач на русском и английском. Решения проверяются в Linux-контейнерах Docker. [Подготовка, чекпойнты и продолжение прогона](neuron_ripper/experiments/code_benchmarks/README.md).

## Прежние эксперименты

В `references/qwen2.5-0.5b/` сохранены отчёты ранних экспериментов на авторских примерах. В них можно проследить, на каком шаге отключение одного канала меняло цифру или закрывающую скобку. Эти результаты относятся к заданиям, записанным в самих отчётах. [Отчёт по шагам генерации](references/qwen2.5-0.5b/phase-timing/summary.md).

## Лицензия

Собственный код проекта распространяется по [MIT](LICENSE). Условия использования сторонних материалов указаны в [NOTICE](NOTICE.md).
