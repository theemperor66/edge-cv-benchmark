# Reference results

Canonical result files used in the thesis, kept for direct comparison when
reproducing the experiments.

| Path | Content |
|------|---------|
| `FINAL_quantization_results.json` | Consolidated Stage-2 quantization results |
| `bootstrap_map_ci/` | Per-model bootstrap mAP confidence intervals (fixed 2000-image subset) |
| `results_yolo_int8_pi_litert.csv` | On-device INT8 latency/energy on the Pi (LiteRT) |
| `results_tflite_int8_accuracy_2000.json` | Quantized accuracy on the 2000-image subset |
| `results_litert_int8_conf025.json`, `results_tflite_int8_conf025.json` | Quantized accuracy at conf 0.25 |
| `stages_experiments/` | Raw measurement data of the final thesis version (Stage 1–3, governor control, Orin), as cited in the thesis |
| `stages_experiments/revision/` | Outputs of the revision analyses in `experiments/revision/` |
