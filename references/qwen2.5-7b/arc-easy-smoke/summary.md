# Standard Benchmark Evaluation (`lm-evaluation-harness`)

- **Suite:** `qwen25-7b`
- **Tasks:** `arc_easy`
- **Limit per task:** `3`
- **Device / dtype:** `cuda` / `bfloat16`

| Model | Params | Compression | arc_easy | Mean | Δ Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_7b` | 7615.6M | 0.0% | 66.67 ± 33.33 | **66.67** | — |

## Evaluated Checkpoints

- **`baseline_7b`:** `/root/ripper-runs/qwen25-7b-0047490624d8/models/Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796` (vocab=`152064`, d_ff=`18944`)
