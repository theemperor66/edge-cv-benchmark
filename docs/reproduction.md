# Reproduction guide

This guide lists the order in which the stages are reproduced. Each stage
directory has its own `README.md` with the script-level detail; this document
gives the sequence and the cross-stage dependencies.

## 0. Setup

1. Install the library in each environment: `pip install -e .` (see `requirements/README.md`).
2. Obtain COCO val2017 (see `data/README.md`). The fixed 2000-image subset is
   selected deterministically by `edgebench.evaluation.dataset`.
3. Configure hardware as in `docs/hardware.md`.

## 1. Baseline (Stage 1)

- Accuracy on the control host: `experiments/stage1_baseline/run_accuracy_mac.py`
  (and `run_accuracy_custom_yolo.py` for the custom YOLO pipeline).
- Latency and energy on the Pi: `run_baseline_experiment.py`, which drives
  `pi_worker.py` and the TC66C meter.

## 2. Quantization (Stage 2)

- Export INT8 models (`experiments/stage2_quantization/export_*`), in the
  environment named by each script.
- Evaluate quantized accuracy (`benchmark_tflite_int8_*`, `benchmark_openvino_int8_accuracy.py`).
- Measure on-device latency/energy (`benchmark_yolo_int8_pi.py`).
- Note: `retest_int8_disambiguation.py` reports mAP 0 for YOLO12s because the
  file tested there is corrupt, not because the model cannot be converted. A new conversion works with
  onnx2tf 2.6.9 and 1.28.8; see `experiments/revision/export_checks/` and `eval_new_exports.py`.
- The files `*_int8.tflite` of the Ultralytics export are dynamic-range models; `*_full_integer_quant.tflite`
  are the static ones.

## 3. Indexing and search (Stage 3)

- `experiments/stage3_indexing/benchmark_sqlite_vec.py` and `stage3_tau_eval.py`.
- Pin the frequency and log it (`experiments/governor/`), and alternate the order of
  the two phases, so that neither DVFS nor phase order can confound the overhead.

## 4. Cross-device excursus

- On the Jetson Orin Nano: build engines (`orin_build_engines.py`), benchmark
  (`orin_bench*.py`, `orin_run_all.sh`), aggregate (`orin_aggregate.py`), and run
  the CLIP retrieval evaluation (`orin_clip_search.py`, `orin_clip_retrieval.py`).

## 5. Validity analyses

- `experiments/validity/`: bootstrap confidence intervals, literature comparison,
  ANN scaling, and the MobileViTv2 recalibration.

## Consolidation and figures

- `tools/consolidate_final_results.py` collects the result files into a single
  table; `tools/generate_german_plots.py` produces the figures.
