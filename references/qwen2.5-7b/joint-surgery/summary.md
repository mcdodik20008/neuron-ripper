# Dense FFN pruning

- **Model:** `/root/ripper-runs/qwen25-7b-0047490624d8/models/Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796` (`d149729398750b98c0af14eb82c78cfe92750796`)
- **Vocabulary:** compacted
- **Device / dtype:** `cuda` / `bfloat16`
- **FFN pruning budget:** `1920` channels/layer (`max_envelope_uniform`)
- **Total compression:** `7,615,616,512` → `6,656,824,832` (**-958,791,680 / -12.59%** parameters)
- **Weight files on disk:** 14525.7 MiB in the input checkpoint, 12696.9 MiB in the text model export.
- **Decode speedup:** `B=1`: **1.03x** | `B=8`: **1.01x**
- **Saved checkpoint:** `/root/ripper-runs/qwen25-7b-0047490624d8/results/joint/joint_checkpoint`
- **Saved checkpoint SHA256:** `1a5227ab155488f4f3bf4abf8ef8026396f21bd78e0fb5d1995ff1c39635902e`
- **Reloaded from disk cleanly:** `True`

## Python calibration corpus

The only RMS profile was `python_compute`. It used 128 prompt and reference-solution pairs from `google-research-datasets/mbpp`, configuration `full`, split `train`, revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`.

The calibration tokenizer produced 10,228 positions (2,149 read, 8,079 compute). The `compute` span contributed 8,079 positions to RMS.

Compute starts at the last token of the prompt and includes the reference solution.

Source SHA-256 `09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae`  
Prepared pairs SHA-256 `745689492eb0daafd1ceaa488d69933e72dc67405f5dfddaea4a315f18e5b4fb`  
Manifest SHA-256 `efd70e6036ead3bb43a006d2da93b1ff4f3bbe040b30b117f3fbe85e7a14630b`

## 1. Engineering Metrics (Memory, Disk & Throughput)

| Stage | Vocab | MLP Width | Unique Params | Weight files (MiB) | Weights VRAM (MiB) | Decode B=8 peak VRAM (MiB) | Prefill (tok/s) | Decode B=1 (tok/s) | Decode B=8 (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `152064` | `18944` | `7,615,616,512` | 14525.7 | 14525.6 | 14688.2 | 4627 | 43.5 | 338.8 |
| `vocab_only` | `98944` | `18944` | `7,234,852,352` | 13799.4 | 13799.4 | 13951.3 | 4684 | 44.6 | 345.4 |
| `joint_vocab_mlp` | `98944` | `17024` | `6,656,824,832` | 12696.9 | 12696.9 | 12807.2 | 4953 | 44.6 | 342.2 |

## 2. Held-out perplexity

Evaluation corpus: wikimedia/wikipedia (20231101.ru and 20231101.en, train split, starting at row 500).

| Stage | RU PPL | EN PPL |
| :--- | ---: | ---: |
| `baseline` | 4.42 | 8.22 |
| `vocab_only` | 4.56 | 8.37 |
| `joint_vocab_mlp` | 6.32 | 11.59 |

## 3. Reloaded Joint Checkpoint Sanity Generation

**Prompt:** `Болга́рский алфави́т — кириллический алфавит болгарского языка. Включает 30 букв — по сравнению с русским, в нём отсутствуют бук`

```text
Болга́рский алфави́т — кириллический алфавит болгарского языка. Включает 30 букв — по сравнению с русским, в нём отсутствуют буквы Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й, Й
```
