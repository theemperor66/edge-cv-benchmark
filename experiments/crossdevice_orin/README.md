# Cross-device excursus — Jetson Orin Nano

The baseline models re-measured on a Jetson Orin Nano, and a per-object CLIP
retrieval evaluation. These scripts are self-contained (they do not import
`edgebench`) and run on the device; see `docs/hardware.md` and `requirements/orin.txt`.

| Script | Role |
|--------|------|
| `orin_build_engines.py` | Build TensorRT engines (FP16/INT8) for the YOLO models |
| `orin_bench.py` | End-to-end FPS and tegrastats power for YOLO TensorRT engines |
| `orin_bench_hard.py` | Same, for the non-YOLO models (DETR, ViTDet, YOLO-NAS, ...) |
| `orin_trt_bench.py` | Generic TensorRT-engine runner (torch CUDA buffers) |
| `orin_run_all.sh` | Benchmark every built engine |
| `orin_aggregate.py`, `orin_summarize.py` | Aggregate runs to mean +/- 95% CI; compare to the Pi baseline |
| `orin_clip_search.py` | Visual CLIP embedding search (detect, crop, embed, query) |
| `orin_clip_bench.py` | CLIP search benchmark over repeated runs (95% CI) |
| `orin_clip_retrieval.py` | CLIP retrieval accuracy against COCO ground truth |

Power is the incremental compute power `P_active - P_idle` from the on-board
INA3221 rails. Speedups are reported against the Pi LiteRT baseline.
