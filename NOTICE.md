# Third-party materials

The MIT license covers the original project software and its accompanying software documentation. The article, datasets, upstream evaluation code and model weights are outside this grant.

- `data/calibration/mbpp-train/pairs.jsonl` is a filtered and reformatted subset of Google Research's Mostly Basic Python Problems (Austin et al., *Program Synthesis with Large Language Models*, 2021). The upstream dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [dataset revision, original task IDs and filtering record](data/calibration/mbpp-train/manifest.json) and the [upstream dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp) identify the source.
- CRUXEval's upstream license is [included with its evaluator integration](neuron_ripper/experiments/code_benchmarks/cruxeval/cruxeval_LICENSE.txt). The other benchmark datasets and upstream evaluators are retrieved from the [specified releases](neuron_ripper/experiments/code_benchmarks/README.md).
- The Wikipedia text caches are generated locally from the [Wikimedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia). The [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) apply to the underlying article text.
