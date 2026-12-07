# Standard Benchmark Evaluation (`lm-evaluation-harness`)

- **Suite:** `qwen25-7b`
- **Tasks:** `arc_easy`, `arc_challenge`, `hellaswag`, `winogrande`, `belebele_rus_Cyrl`
- **Limit per task:** `FULL (official)`
- **Device / dtype:** `cuda` / `bfloat16`

| Model | Params | Compression | arc_easy | arc_challenge | hellaswag | winogrande | belebele_rus_Cyrl | Mean | Δ Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_7b` | 7615.6M | 0.0% | 77.53 ± 0.86 | 51.28 ± 1.46 | 78.85 ± 0.41 | 72.85 ± 1.25 | 82.11 ± 1.28 | **72.52** | — |
| `mbpp1920_7b` | 6656.8M | -12.6% | 74.20 ± 0.90 | 48.38 ± 1.46 | 73.13 ± 0.44 | 71.98 ± 1.26 | 79.22 ± 1.35 | **69.38** | -3.14 pp |

## Evaluated Checkpoints

- **`baseline_7b`:** `/root/ripper-runs/qwen25-7b-0047490624d8/models/Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796` (vocab=`152064`, d_ff=`18944`)
- **`mbpp1920_7b`:** `/root/ripper-runs/qwen25-7b-0047490624d8/results/joint/joint_checkpoint` (vocab=`98944`, d_ff=`17024`)
