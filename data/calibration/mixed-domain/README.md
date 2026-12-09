# Mixed-Domain Non-MBPP Calibration Corpus

128 sequences of exactly 80 compact-tokenizer tokens each (10,240 tokens total), matching the token budget of MBPP-train `full` (10,228 tokens) without any MBPP/HumanEval/CRUXEval data.

- `en_text` (32 x 80 = 2,560 tokens): English Wikipedia (`data/wiki_cal.json`)
- `ru_text` (32 x 80 = 2,560 tokens): Russian Wikipedia (`data/wiki_cal.json`)
- `kotlin` (32 x 80 = 2,560 tokens): `JetBrains/KExercises`
- `python` (32 x 80 = 2,560 tokens): `Nan-Do/code-search-net-python`
