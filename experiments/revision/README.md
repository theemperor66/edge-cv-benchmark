# Controlled measurements and analyses

Scripts of the two Raspberry Pi sessions of 22 December 2026 (`pi_*`) and the analyses behind the values in the thesis.

Paths: `THESIS_ROOT` defaults to `results/reference/` (raw thesis data shipped here). "Original tree" means the script also needs the original experiment tree (`BSC_CV_ROOT`) with model weights and COCO val2017.

| Script | Content | Needs | Output | Thesis |
|---|---|---|---|---|
| `paired_bootstrap_map.py` | Paired percentile bootstrap of mAP differences on identical resamples (first 2000 val2017 ids, B = 1000, seed 42); reproduces the stored marginal intervals exactly | original tree | `paired_bootstrap_map.json` | 5.2.2, 5.4.2 |
| `lit_protocol_map.py` | Re-evaluation of 11 Stage-1 models at conf 0.001 with pycocotools; check of the MobileNetV3-SSD preprocessing | original tree | `lit_protocol_map.json` | 5.4.2, literature table |
| `pycocotools_crosscheck.py` | Thesis evaluator vs. pycocotools on saved detections | original tree | `pycocotools_crosscheck.json` | A.4 |
| `spearman_bootstrap.py` | Rank correlations of the first baseline run with bootstrap intervals (13 models); the thesis uses `spearman_controlled.py` | self-contained | `spearman_bootstrap.json` | - |
| `measurement_precision.py` | Spread within runs, between repetitions and across sessions | self-contained | `measurement_precision.json` | 5.4.2 |
| `stage3_monitor_bias.py` | Cause and size of the apparent throughput gain with indexing: grid test, all runs with intervals and timing bound | self-contained | `stage3_monitor_bias.json` | 5.3.2, indexing table |
| `stage3_stub_replay.py` | Replay of the original task functions with a constant-latency stub detector (timing-based, not bit-reproducible) | original tree | `stage3_stub_replay.json` | 5.3.2 |
| `stage3_write_path.py` | Identifies the write path of each run from file sizes; measures storage growth up to 10^5 records (needs sqlite-vec 0.1.6 and a Python with loadable extensions) | original tree | `stage3_write_path.json` | 5.3.2, 5.3.3 |
| `stage3_overhead_stats.py` | Window lengths, frame counts and paired statistics of the 17-Jan run and the control run | self-contained | `stage3_overhead_stats.json` | 5.3.2 |
| `fa3_filter_check.py` | 3000 random filter queries against a brute-force reference | original tree | `fa3_filter_check.json` | 5.4.4 |
| `eval_tau_cv.py` | Held-out evaluation of the reject threshold | original tree | `tau_cv.json` | 4.3, 5.3.1 |
| `model_complexity_yolov5u.py` | Parameters and GFLOPs of the YOLO weights actually evaluated | ultralytics | `model_complexity_yolo.json` | complexity table |
| `clip_vitb32_flops.py` | Analytic GFLOPs of the CLIP ViT-B/32 image encoder | none | stdout | 4.3 |
| `fig_stage3_bias.py`, `fig_governor_timeseries.py` | Generate the two Stage-3 figures (TikZ) from the raw logs | self-contained | figures/experiments/ | 5.3.2 |
| `pi_session.py`, `pi_worker_fixed.py`, `pi_supervisor.py`, `pi_followup.sh` | Pi session of 22 December 2026: host script, worker with corrected window timing, restart logic, last block. As used, host name anonymised | Pi 5, JT-TC66C | `pi_session_2026-12-22/` | 5.1-5.3 |
| `pi_session_analysis.py` | All derived values of that session (speed-up decomposition, indexing overhead, endurance run, repeats) | self-contained | `analysis.json` | 5.2.2, 5.3.2, 6.1 |
| `pi_env_comparison.py` | Same models in three PyTorch 2.7.0 environments | self-contained | `env_comparison.json` | 5.1.2 |
| `pi_blas_diag.py` | Diagnosis of the thread contention between OpenBLAS and OpenMP | Pi 5 | `blasdiag.log` | 5.1.2 |
| `pi_sqlite_scaling.py`, `pi_vec_neon.py`, `pi_normalized_schema.py` | Search latency from 10^3 to 10^6 records, NEON control, normalised schema | Pi 5 | CSV | 5.3.3 |
| `pi_clip_latency.py` | CLIP ViT-B/32 image and text encoder | Pi 5 | CSV | 4.3, 5.3.4 |
| `export_checks/`, `eval_new_exports.py` | New conversion of eight YOLO models (FP32, dynamic range, static INT8), operator lists of the INT8 files, test of the corrupt YOLO12s file, isolation of the failing LiteRT kernel; paths anonymised | original tree, onnx2tf, AI Edge Quantizer | `new_exports_map.json` | 5.2.2 |
| `verify_thesis.py` | Recomputes the key numbers of the thesis from the raw data and compares them with text and tables | LaTeX sources of the thesis (`THESIS_SRC`, not in this repository) | `verify_thesis_output.txt` | A.3 |
| `quant_literature.csv` | Published accuracy losses of quantization techniques with source and table number | - | - | 5.2.2, literature table |
| `count_macs.py` | Multiply-accumulates of YOLO-NAS S, YOLOv5/8, RT-DETR L, DETR, MobileNetV3-SSD | original tree | `count_macs_result.txt` | complexity table |
| `integrated_prototype.py`, block `proto` | Pipeline with bounded queue, writer thread, normalised schema and reject rule in the query path, measured on the Pi | Pi 5, fastembed | `pi_session_2026-12-22b/` | 5.3.3 |
| `make_bench_images.py`, blocks `phase1`, `newint8`, `mmfp` of `pi_session.py` | FP32 baseline of all 13 models, FP32 / dynamic-range / static INT8 of five YOLO models, static INT8 with `BATCH_MATMUL` in FP32 | Pi 5, JT-TC66C | `pi_session_2026-12-22b/` | 5.2.1, 5.2.2 |
| `pi_session_b_analysis.py`, `phase1_statements.py` | All derived values of these blocks (validity rule, latency, energy, intervals) | self-contained | `analysis_b.json` | 5.2, 5.3.3 |
| `export_checks/bmm_zero_point.py`, `export_checks/litert_version_check.py` | Root cause of the silent INT8 failure: XNNPACK in LiteRT 2.1.0/2.1.2 ignores the zero point of the second operand of INT8 `BATCH_MATMUL`; 1.3.0 and 2.4.1 are correct | ai-edge-litert | stdout | 5.2.2 |
| `pi_accuracy.py`, `eval_pi_accuracy.py` | mAP of the decisive INT8 files executed on the Pi itself, compared with the off-device run | Pi 5, original tree | `pi_accuracy.json` | 5.1.2, 5.2.2 |
| `pi_embed_latency.py` | Latency of the text encoder | Pi 5, fastembed | `embed_latency.json` | 5.3.3 |
| `spearman_controlled.py` | Rank correlations of the controlled baseline with bootstrap intervals | self-contained | `spearman_controlled.json` | 5.2.1, 5.4.2 |
| `bootstrap_channel_fix.py` | Intervals for YOLO-NAS S and ViTDet-B after correcting the colour-channel order | original tree | `bootstrap_channel_fix.json` | A.6 |

Self-contained check:

```
python experiments/revision/stage3_monitor_bias.py
python experiments/revision/measurement_precision.py
python experiments/revision/spearman_bootstrap.py
python experiments/revision/pi_session_analysis.py
python experiments/revision/pi_env_comparison.py
git diff --stat results/reference/   # expected: no changes
```

## Known issue: thread contention in the conda-forge build of PyTorch 2.7.0

On the Pi 5 this build links the pthreads variant of OpenBLAS, whose threads compete with the OpenMP threads of PyTorch. YOLO12, YOLO26, DETR,
RT-DETR L and MobileNetV3-SSD run up to about four times slower; YOLOv5 and YOLOv8 are not affected. Set `OPENBLAS_NUM_THREADS=1` or use the PyPI wheel, which is
also faster overall. The baseline of the thesis uses the PyPI wheel; see `env_comparison.json`.

## Known issue in the measurement code

`_throughput_task()` in `experiments/stage1_baseline/pi_worker.py` stops its clock after leaving `with SystemMonitor(...)`. Leaving it waits for a
thread that sleeps in 0.5-s steps, so the window is 0 to 0.5 s too long. Effect: up to 3.3 % lower throughput in 15-s windows, 1.7 % in 30-s
windows, 0.8 % in 60-s windows; per-inference latencies are not affected. The published data were measured with this version, so the code is left as it was
used. For new measurements, use `pi_worker_fixed.py`.
