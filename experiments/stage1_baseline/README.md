# Stage 1 — Baseline

Accuracy, latency, and energy for the 13 baseline detectors on the Raspberry Pi 5,
under a single measurement protocol. Latency and energy are measured on-device;
accuracy is measured on the control host (it is hardware-independent given the
model, images, and pre/post-processing).

| Script | Role |
|--------|------|
| `run_baseline_experiment.py` | Orchestrates latency/energy/FPS over SSH; drives the Pi and the TC66C meter |
| `pi_worker.py` | Runs on the Pi; executes a model and returns timing |
| `run_accuracy_mac.py` | Accuracy on the control host for the standard detectors |
| `run_accuracy_custom_yolo.py` | Accuracy for YOLOv8s/12s via the custom letterbox + post-processing (ONNX) |
| `benchmark_accuracy.py` | Generic accuracy entry point |

The latency and energy values in the thesis come from the controlled repetition of this stage
(block `phase1` in `experiments/revision/`); the first run is kept in
`results/reference/stages_experiments/stage1_baseline_models/`.

Environment: control host `requirements/base.txt`; device `requirements/device.txt`.
Run from the repository root, e.g. `python experiments/stage1_baseline/run_accuracy_mac.py`.
Arguments are documented in each script's module docstring.
