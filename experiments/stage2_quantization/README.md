# Stage 2 — INT8 quantization

Post-training INT8 quantization and a quantization-aware-training comparison.
Export is toolchain-sensitive; each export script names its required environment
in the module docstring. Accuracy of quantized models is hardware-independent and
is evaluated on the control host; on-device latency and energy are measured on the Pi.

| Script | Role |
|--------|------|
| `export_pqt_selected_models.py` | OpenVINO INT8 export for the selected models (x86) |
| `export_int8_ultralytics_native.py` | YOLO12s INT8 via the Ultralytics-native exporter |
| `quantize_yolo12s_int8.py` | YOLO12s INT8 via NNCF (200 COCO calibration images) |
| `export_yolo_nas_tflite_int8.py` | YOLO-NAS S to TFLite INT8 (ONNX, then onnx2tf) |
| `export_mobilevitv2_ssd_tflite_int8.py` | MobileViTv2-SSD to TFLite INT8 |
| `colab/_cell4_qat.py`, `colab/_build_quant_notebook.py` | Quantization-aware training (Route B) |
| `benchmark_tflite_int8_accuracy.py` | Quantized accuracy on COCO val (conf 0.001) |
| `benchmark_tflite_int8_conf025.py` | Quantized accuracy at the deployment operating point |
| `benchmark_openvino_int8_accuracy.py` | Quantized accuracy for the OpenVINO models |
| `benchmark_yolo_int8_pi.py` | On-device latency/energy for the INT8 models |
| `retest_int8_disambiguation.py` | Traces mAP = 0 of an early YOLO12s INT8 file to that file; new conversions work (`experiments/revision/export_checks/`) |

Calibration uses 200–300 images from COCO train2017 (never val2017). Latency
and energy in the thesis come from the controlled runs in `experiments/revision/`
(blocks `newint8` and `mmfp`), under the same protocol as the FP32 baseline.
