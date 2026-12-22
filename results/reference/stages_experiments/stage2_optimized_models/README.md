# Stage 2: earlier INT8 measurements (Raspberry Pi 5)

The Stage-2 latencies and energies in the thesis come from `../pi_session_2026-12-22b/`. This directory keeps the earlier runs.

| File | Content | Used in the thesis |
|------|---------|--------------------|
| `results_yolo_int8_pi_litert.csv` | INT8 runs in LiteRT, 4 threads, governor `performance` at 2.4 GHz, 2026-06-23 | A.4, Route B: 217.7 against 214.3 ms (`yolov8s_qat`, `yolov8s_ptq`) |
| `baseline_yolo26_fp32.csv` | FP32 runs of YOLOv8s, YOLO26n and YOLO26s in the same session | - |
| `FINAL_quantization_results.json` | Consolidated mAP, bootstrap intervals, latency and energy of these runs | - |
| `performance_litert_pi.csv` | INT8 runs under `ondemand`, 2026-01-16 | - |
| `results_litert_conf025.json` | LiteRT accuracy check at conf 0.25, 2026-01-16 | - |

`theoretical_fps` = 1000 / `mean_latency_ms`; `inference_rate` is the wall-clock rate over the energy window and is used to derive the energy per inference.
