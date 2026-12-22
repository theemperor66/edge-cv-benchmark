# Raw Stage-3 indexing runs (January 2026, unchanged copies)

One row per repetition: a detection-only window (`det_only`) followed by a window with indexing (`det_idx`).

| File | Model | Repetitions x window | Write path (identified by file size, `stage3_write_path.json`) |
|---|---|---|---|
| `indexing_20260116_234633.csv` | YOLOv8n FP32 | 10 x 60 s | full: row + embedding BLOB + sqlite-vec table |
| `indexing_20260117_113543.csv` | YOLOv8n FP32 | 5 (2) x 30 s | row + BLOB |
| `indexing_20260117_114954.csv` | YOLOv8n FP32 | 5 x 15 s | row + BLOB |
| `indexing_20260117_123542.csv` | YOLOv8s FP32/INT8 | 5 x 15 s | row + BLOB |
| `indexing_20260118_181859.csv`, `..._182414.csv` | YOLOv8s INT8 | 1 x 60 s | row only (no embedding) |

The two governor-control files (18 January, 18:28 and 18:31) are in `../cpu_governor_test/`.
Known timing bias: the `det_only` window includes the shutdown of a monitoring thread (0 to 0.5 s); see
`scripts/revision/stage3_monitor_bias.py`.
