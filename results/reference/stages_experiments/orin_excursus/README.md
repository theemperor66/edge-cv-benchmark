# Jetson Orin Nano excursus (June 2026, unchanged raw files)

| File | Content | Thesis |
|---|---|---|
| `orin_baseline_n5.csv` | FP32 TensorRT baseline, 4-5 runs per model | Sec. 5.2.3, `tab:orin_baseline` |
| `orin_fps_power_n5.csv` | Precision ladder FP32/FP16/INT8 with power, 5 runs | `tab:jetson_orin` |
| `orin_hard.csv` | Models outside the common TensorRT path, 3-5 runs | `tab:orin_extended` |
| `clip_bench.csv` | CLIP encoder and vector-search latency/power | `tab:orin_clip` |
| `clip_retrieval_*.csv/json` | Retrieval metrics against COCO ground truth; manual adjudication of 8 free-text queries | Sec. 5.3.4 |
